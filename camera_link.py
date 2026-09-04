"""camera_link.py - the Pi-to-Jetson RGB-D wire, and the only definition of it.

ONE FRAME IS FOUR PARTS, exactly as pi5-jetson-link-plan section 6 specifies:

    0   JSON header      ids, clocks, intrinsics, sizes, formats, gimbal
    1   colour           JPEG bytes
    2   depth            zstd, uint16 little-endian, row major
    3   detections       JSON array, or empty

Multipart so a consumer that falls behind drops a WHOLE frame cleanly rather
than desynchronising, which is the failure a single concatenated buffer has
and which shows up as a room coloured with the previous frame's pixels.

WHY IMAGES AND NOT A CLOUD, and this is the single most important choice in
the design. pi5-jetson-link-plan section 3 measured it on the actual D455:

    XYZRGB point cloud, 720p             3.54 Gbps    impossible
    raw depth + raw colour, 720p         1.11 Gbps    over the limit
    compressed depth + colour, 720p       188 Mbps    a fifth of gigabit
    compressed depth + colour, 848x480     74 Mbps    fits over Wi-Fi today

So the Pi never materialises a cloud at all. It ships the two images and the
Jetson - which has the pose, the voxels and a GPU - does the rest.

THIS ALSO SETTLES A DISAGREEMENT BETWEEN TWO DOCUMENTS, and it is worth
naming rather than leaving for someone to trip over. REALSENSE_PLAN 16.1
concluded the opposite - that the fusion must run ON THE PI, with voxel
centres going out and colours coming back - because it estimated raw RGB-D at
933 Mbit/s and correctly said that does not fit. That estimate was for RAW
frames. Compressed, measured, it is 188. So 16.1's arithmetic is right and
its premise was superseded by a measurement taken the next day.

Two further reasons the frames have to cross anyway, either of which alone
would decide it:

  THE DGX NEEDS THEM. REALSENSE_PLAN 18.2: "the session log must carry the
  raw cloud, the RGB frames, the pose, the gimbal angles and the intrinsics
  ... A colour pipeline that only keeps the fused result throws away exactly
  the inputs the DGX pass would want. Record the inputs, not just the
  output." A Pi that fuses locally and sends only colours produces no such
  recording anywhere.

  THE POSE LIVES ON THE JETSON. Fusing on the Pi means shipping the pose
  stream over and interpolating it there, which puts the tightest clock
  budget in the design (16.2: about 4 ms) on the far side of the link. Fusing
  on the Jetson leaves pose and voxels in the same process and only the
  frame's capture timestamp has to cross.

-- CLOCKS, WHICH ARE NAMED BECAUSE THIS PROJECT HAS PAID FOR THEM TWICE ----

CLAUDE.md 15.4 and 20.23 are the same bug: two clocks compared that were not
the same clock, in one process both times. There are three here and two of
them are on different machines (REALSENSE_PLAN 16.2). So every timestamp in
the header carries the name of the clock it came from IN THE FIELD NAME:

    t_capture_ns    the RealSense frame's own HARDWARE timestamp. Monotonic
                    within a session, and it is the only one that says when
                    the photons landed.
    t_pi_ns         the Pi's CLOCK_REALTIME when the frame was published.
                    Comparable with the Jetson's realtime clock only to
                    whatever chrony has achieved, which is why
                    `clock_offset_ns` exists and is measured rather than
                    assumed.
    t_rx_ns         the Jetson's CLOCK_REALTIME on arrival. Stamped by the
                    RECEIVER, so it is absent from a frame on the wire and
                    present in a recording.

`Frame.link_latency_s()` is the only place two of them are subtracted here,
and its docstring says out loud that the answer carries the machines' clock
offset as a bias rather than quietly correcting it. The conversion that
matters - shutter time to the clock the poses are stamped with - lives in
`camera_client.CameraColourWorker._pose_for`, written as one named
cross-machine subtraction and two same-clock ones.

-- WHAT THIS MODULE DOES AND DOES NOT DO ----------------------------------

It is a CODEC and nothing else: `encode_frame` and `decode_frame` are pure
functions over bytes, so both ends and every test can use them without a
socket, without ZeroMQ and without a camera. `Publisher` and `Subscriber` are
thin ZeroMQ wrappers underneath, and `pyzmq` is imported lazily so this file
loads on a machine that has never heard of it - which the dev box and the
test runner both are.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Bumped when the PART LAYOUT or the meaning of a field changes, never for an
# added optional field. A consumer refuses a version it does not know rather
# than reading a frame the wrong way round, because the wrong way round here
# is a room coloured plausibly and incorrectly.
WIRE_VERSION = 1

TOPIC = b"rgbd"

# JPEG quality. pi5-jetson-link-plan section 3 measured 85 as the sweet spot:
# 13.35x to 13.89x on real D455 scenes, 194 KB a frame at 720p. Higher buys
# little on a 20%-utilised link and lower starts showing blocking artifacts on
# flat walls, which is most of what this camera looks at.
JPEG_QUALITY = 85

# zstd level for depth. DEPTH MUST STAY LOSSLESS: a lossy depth artifact does
# not blur the picture, it moves geometry, and this depth is what the
# occlusion test in colour_fusion.py trusts. Level 1 measured 3.15x to 3.72x
# and is the right default; RVL would be faster again and is not needed at
# this utilisation.
ZSTD_LEVEL = 1

# The D455 reports its own depth scale (metres per uint16 unit, typically
# 0.001). It rides the header rather than being assumed, for the same reason
# the intrinsics do: a second copy of a device property is the mildest form of
# the failure that has bitten this project ten times.
DEFAULT_DEPTH_SCALE = 0.001


class WireError(ValueError):
    """A frame that cannot be trusted. Never raised for a frame that is
    merely old, only for one that is malformed or of an unknown version."""


# --------------------------------------------------------------------------
# codecs, each with its dependency named at the point of use
# --------------------------------------------------------------------------

def _cv2():
    try:
        import cv2
    except ImportError as e:                        # pragma: no cover
        raise WireError(
            "JPEG needs opencv. On the Pi: pip install opencv-python-headless"
        ) from e
    return cv2


def _zstd():
    try:
        import zstandard
    except ImportError as e:                        # pragma: no cover
        raise WireError("depth needs zstandard: pip install zstandard") from e
    return zstandard


def encode_colour(bgr: np.ndarray, quality: int = JPEG_QUALITY) -> bytes:
    """(H, W, 3) uint8 BGR to JPEG bytes.

    BGR because that is what cv2 encodes and decodes natively and what
    `colour_fusion.fuse_frame` therefore expects. Converting to RGB here would
    mean converting back on the far side, twice per frame, to change nothing.
    """
    cv2 = _cv2()
    a = np.asarray(bgr)
    if a.ndim != 3 or a.shape[2] != 3 or a.dtype != np.uint8:
        raise WireError("colour must be (H, W, 3) uint8 BGR")
    ok, buf = cv2.imencode(".jpg", a, [int(cv2.IMWRITE_JPEG_QUALITY),
                                       int(quality)])
    if not ok:
        raise WireError("cv2.imencode failed on the colour frame")
    return buf.tobytes()


def decode_colour(blob: bytes) -> np.ndarray:
    cv2 = _cv2()
    a = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
    if a is None:
        raise WireError("colour part is not a decodable JPEG")
    return a


def encode_depth(z16: np.ndarray, level: int = ZSTD_LEVEL) -> bytes:
    """(H, W) uint16 raw depth units to zstd bytes, little-endian row major."""
    a = np.asarray(z16)
    if a.ndim != 2:
        raise WireError("depth must be (H, W)")
    if a.dtype != np.uint16:
        raise WireError(f"depth must be uint16 raw units, not {a.dtype}; the "
                        "scale is a header field, not a conversion")
    return _zstd().ZstdCompressor(level=level).compress(
        np.ascontiguousarray(a, dtype="<u2").tobytes())


def decode_depth(blob: bytes, height: int, width: int) -> np.ndarray:
    raw = _zstd().ZstdDecompressor().decompress(blob)
    want = height * width * 2
    if len(raw) != want:
        raise WireError(f"depth is {len(raw)} bytes, header says "
                        f"{height}x{width} needs {want}")
    return np.frombuffer(raw, dtype="<u2").reshape(height, width)


# --------------------------------------------------------------------------
# the frame
# --------------------------------------------------------------------------

@dataclass
class Frame:
    """One decoded RGB-D frame plus everything needed to place it.

    `depth_m` is a PROPERTY rather than a field so the raw uint16 and the
    scale stay together until something actually wants metres. Converting on
    decode would allocate a float array per frame for a consumer that may only
    want the header.
    """

    seq: int
    t_capture_ns: int
    t_pi_ns: int
    intrinsics: Dict[str, Any]
    depth_scale: float
    colour_bgr: np.ndarray
    depth_z16: np.ndarray
    detections: List[Dict[str, Any]] = field(default_factory=list)
    # Gimbal angles as MEASURED, with their own timestamp, because
    # REALSENSE_PLAN 2.1 is explicit that "a commanded angle is not an angle"
    # and CLAUDE.md 17.3 is the record of what happens when a measurement is
    # replaced by a model of the command. None means no gimbal was connected,
    # which is a different thing from an angle of zero and is recorded as one.
    pan_left_deg: Optional[float] = None
    tilt_down_deg: Optional[float] = None
    t_gimbal_ns: Optional[int] = None
    # Stamped by the receiver, so it is None on anything freshly encoded.
    t_rx_ns: Optional[int] = None
    meta: Dict[str, Any] = field(default_factory=dict)
    # The four parts exactly as they arrived, kept only when the caller asks.
    # `camera_session` writes these BYTE FOR BYTE rather than re-encoding, so
    # an offline pass gets what the camera produced and not what this build
    # thought of it. Re-encoding a JPEG to store it would add a second
    # generation of loss to the one input the DGX cannot recover.
    raw_parts: Optional[List[bytes]] = None

    @property
    def depth_m(self) -> np.ndarray:
        return self.depth_z16.astype(np.float32) * float(self.depth_scale)

    @property
    def shape(self) -> Tuple[int, int]:
        return (int(self.depth_z16.shape[0]), int(self.depth_z16.shape[1]))

    def link_latency_s(self) -> Optional[float]:
        """Publish-to-receive, in REALTIME on two machines. None if not
        received yet.

        THIS IS ONLY AS GOOD AS chrony. It subtracts the Pi's realtime clock
        from the Jetson's, so it carries their offset as a bias, and a
        negative answer means the offset is larger than the latency rather
        than meaning a frame arrived before it was sent. It is reported, not
        corrected, because a corrected number would hide exactly the
        disagreement it exists to reveal.
        """
        if self.t_rx_ns is None:
            return None
        return (self.t_rx_ns - self.t_pi_ns) * 1e-9


def encode_frame(seq: int,
                 colour_bgr: np.ndarray,
                 depth_z16: np.ndarray,
                 intrinsics: Dict[str, Any],
                 *,
                 t_capture_ns: Optional[int] = None,
                 t_pi_ns: Optional[int] = None,
                 depth_scale: float = DEFAULT_DEPTH_SCALE,
                 detections: Optional[Sequence[Dict[str, Any]]] = None,
                 pan_left_deg: Optional[float] = None,
                 tilt_down_deg: Optional[float] = None,
                 t_gimbal_ns: Optional[int] = None,
                 quality: int = JPEG_QUALITY,
                 level: int = ZSTD_LEVEL,
                 meta: Optional[Dict[str, Any]] = None,
                 ) -> List[bytes]:
    """The four parts, ready for `socket.send_multipart`.

    The intrinsics ride EVERY frame. They cost about 100 bytes and they mean
    the Jetson never needs a configuration step or a startup ordering
    dependency, which is pi5-jetson-link-plan section 6's reasoning and is the
    same discipline `cloud_map.delta` uses for the cut list.
    """
    c = np.asarray(colour_bgr)
    d = np.asarray(depth_z16)
    if c.shape[:2] != d.shape:
        raise WireError(f"colour {c.shape[:2]} and depth {d.shape} differ; "
                        "align depth to colour on the producer "
                        "(rs.align(rs.stream.color)) before encoding")
    h, w = int(d.shape[0]), int(d.shape[1])
    if int(intrinsics.get("width", w)) != w or \
            int(intrinsics.get("height", h)) != h:
        raise WireError(f"intrinsics say "
                        f"{intrinsics.get('width')}x{intrinsics.get('height')} "
                        f"and the frame is {w}x{h}")
    now = time.time_ns()
    header = {
        "v": WIRE_VERSION,
        "seq": int(seq),
        "t_capture_ns": int(now if t_capture_ns is None else t_capture_ns),
        "t_pi_ns": int(now if t_pi_ns is None else t_pi_ns),
        "width": w,
        "height": h,
        "colour_format": "jpeg",
        "depth_format": "zstd-u16le",
        "depth_scale": float(depth_scale),
        "intrinsics": dict(intrinsics),
        "pan_left_deg": pan_left_deg,
        "tilt_down_deg": tilt_down_deg,
        "t_gimbal_ns": t_gimbal_ns,
        "meta": dict(meta or {}),
    }
    return [json.dumps(header, separators=(",", ":")).encode(),
            encode_colour(c, quality),
            encode_depth(d, level),
            json.dumps(list(detections or []),
                       separators=(",", ":")).encode()]


def decode_frame(parts: Sequence[bytes],
                 t_rx_ns: Optional[int] = None,
                 keep_raw: bool = False) -> Frame:
    """The inverse. `t_rx_ns` is the RECEIVER's realtime clock, and it is the
    caller's job to pass it because only the caller knows when it arrived.

    `keep_raw` attaches the parts to the frame for verbatim recording. It is
    off by default because holding a frame's bytes alive for a consumer that
    only wanted the header is how a 30 Hz stream becomes a memory leak."""
    if len(parts) < 3:
        raise WireError(f"a frame is 4 parts, got {len(parts)}")
    try:
        h = json.loads(parts[0].decode())
    except Exception as e:
        raise WireError(f"header is not JSON: {e}") from e
    if not isinstance(h, dict):
        raise WireError("header is not a JSON object")
    v = int(h.get("v", -1))
    if v != WIRE_VERSION:
        raise WireError(f"wire version {v}, this build speaks {WIRE_VERSION}")
    if h.get("colour_format") != "jpeg" or h.get("depth_format") != "zstd-u16le":
        raise WireError(f"unknown formats {h.get('colour_format')!r} / "
                        f"{h.get('depth_format')!r}")
    hh, ww = int(h["height"]), int(h["width"])
    colour = decode_colour(parts[1])
    if colour.shape[:2] != (hh, ww):
        raise WireError(f"colour decoded to {colour.shape[:2]}, header says "
                        f"{(hh, ww)}")
    depth = decode_depth(parts[2], hh, ww)
    det: List[Dict[str, Any]] = []
    if len(parts) > 3 and parts[3]:
        try:
            got = json.loads(parts[3].decode())
            det = list(got) if isinstance(got, list) else []
        except Exception:
            # A malformed detection list must not cost the frame its colour.
            # Geometry and colour are the job; boxes are a passenger.
            det = []
    return Frame(seq=int(h.get("seq", 0)),
                 t_capture_ns=int(h["t_capture_ns"]),
                 t_pi_ns=int(h["t_pi_ns"]),
                 intrinsics=dict(h.get("intrinsics") or {}),
                 depth_scale=float(h.get("depth_scale", DEFAULT_DEPTH_SCALE)),
                 colour_bgr=colour,
                 depth_z16=depth,
                 detections=det,
                 pan_left_deg=h.get("pan_left_deg"),
                 tilt_down_deg=h.get("tilt_down_deg"),
                 t_gimbal_ns=h.get("t_gimbal_ns"),
                 t_rx_ns=t_rx_ns,
                 meta=dict(h.get("meta") or {}),
                 raw_parts=[bytes(b) for b in parts] if keep_raw else None)


# --------------------------------------------------------------------------
# the sockets, which are thin on purpose
# --------------------------------------------------------------------------

# THERE IS NO ZMQ_TCP_NODELAY, and both sockets below used to set one.
# pi5-jetson-link-plan section 5 lists "TCP_NODELAY on the ZeroMQ sockets" as a
# tuning step, which is right about the GOAL and wrong about the mechanism:
# libzmq sets TCP_NODELAY itself on every TCP connection it opens
# (`tcp.cpp: tune_tcp_socket`), so there is no option to set and asking for one
# raises `AttributeError: module 'zmq' has no attribute 'TCP_NODELAY'` the
# first time a socket is opened. Nagle is already off; nothing is lost by
# deleting the line, and pyzmq 27.2.0 / libzmq 4.3.5 offers only
# TCP_KEEPALIVE*, TCP_MAXRT and TCP_ACCEPT_FILTER.


def _zmq():
    try:
        import zmq
    except ImportError as e:                        # pragma: no cover
        raise WireError("the link needs pyzmq: pip install pyzmq") from e
    return zmq


class Publisher:
    """PUB with a send high water mark of 1.

    CONFLATE would be the obvious choice and it is WRONG FOR MULTIPART: it
    keeps only the last MESSAGE PART, so a four-part frame arrives as one
    part and every frame is malformed. A high water mark of 1 with
    `ZMQ_XPUB_NODROP` off gives the behaviour that is actually wanted - drop
    the old frame, keep the new one - at whole-frame granularity.
    """

    def __init__(self, endpoint: str = "tcp://*:5556", hwm: int = 1):
        zmq = _zmq()
        self.ctx = zmq.Context.instance()
        self.sock = self.ctx.socket(zmq.PUB)
        self.sock.setsockopt(zmq.SNDHWM, int(hwm))
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.bind(endpoint)
        self.endpoint = endpoint
        self.sent = 0

    def send(self, parts: Sequence[bytes]) -> None:
        self.sock.send_multipart([TOPIC] + list(parts))
        self.sent += 1

    def close(self) -> None:
        try:
            self.sock.close(0)
        except Exception:
            pass


class Subscriber:
    """SUB with the same high water mark, and a receive that can time out."""

    def __init__(self, endpoint: str = "tcp://127.0.0.1:5556", hwm: int = 1,
                 keep_raw: bool = False):
        zmq = _zmq()
        self.keep_raw = bool(keep_raw)
        self.ctx = zmq.Context.instance()
        self.sock = self.ctx.socket(zmq.SUB)
        self.sock.setsockopt(zmq.RCVHWM, int(hwm))
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.setsockopt(zmq.SUBSCRIBE, TOPIC)
        self.sock.connect(endpoint)
        self.endpoint = endpoint
        self.received = 0
        self.malformed = 0

    def recv(self, timeout_ms: int = 1000) -> Optional[Frame]:
        """The next frame, or None on timeout. A MALFORMED frame is counted
        and skipped rather than raised: one bad frame on a link that is
        otherwise working must not take the colour thread down with it."""
        zmq = _zmq()
        if not self.sock.poll(timeout_ms, zmq.POLLIN):
            return None
        parts = self.sock.recv_multipart()
        if parts and parts[0] == TOPIC:
            parts = parts[1:]
        try:
            f = decode_frame(parts, t_rx_ns=time.time_ns(),
                             keep_raw=self.keep_raw)
        except WireError:
            self.malformed += 1
            return None
        self.received += 1
        return f

    def close(self) -> None:
        try:
            self.sock.close(0)
        except Exception:
            pass
