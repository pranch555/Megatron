"""test_frontend.py - the browser half, checked from python.

Three things, none of which can be established by reading the code:

  1  every asset the page asks for is actually served, with a sane content
     type. A 404 on app.js is a blank screen with no error anywhere.
  2  web/app.js and web/sw.js parse. A syntax error in a zero-build page is a
     white screen and a console message nobody is looking at.
  3  the map decoder in app.js agrees with the encoder in world_map.py,
     exactly, including the vertical flip. Two implementations of one binary
     format in two languages is the classic silently-wrong pairing: a wrong
     row order draws a plausible room that is not the room, and every click
     then lands somewhere else.

(2) and (3) need node, which the Jetson does not have and does not need - the
browser is the runtime there. Without node those two are SKIPPED and say so,
rather than passing quietly.

Run:  python tests/test_frontend.py
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import world_map as wm                                           # noqa: E402
from tank_api import CommandQueue, SnapshotBuffer                # noqa: E402
from webserver import TankServer                                 # noqa: E402

WEB = os.path.join(ROOT, "web")
FAILED = []
SKIPPED = []


def check(name, cond, detail=""):
    if cond:
        print(f"  ok    {name}")
    else:
        FAILED.append(name)
        print(f"  FAIL  {name}  {detail}")


def skip(name, why):
    SKIPPED.append(name)
    print(f"  skip  {name}  ({why})")


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


# ---------------------------------------------------------------------------

def test_assets_exist():
    print("\n1. every asset the page references")
    html = open(os.path.join(WEB, "index.html"), encoding="utf-8").read()

    refs = set(re.findall(r'(?:src|href)="([^"#:]+)"', html))
    refs.discard("")
    for r in sorted(refs):
        check(f"index.html -> {r}", os.path.isfile(os.path.join(WEB, r)))

    manifest = json.load(open(os.path.join(WEB, "manifest.webmanifest"),
                              encoding="utf-8"))
    for icon in manifest["icons"]:
        check(f"manifest -> {icon['src']}",
              os.path.isfile(os.path.join(WEB, icon["src"])))

    sw = open(os.path.join(WEB, "sw.js"), encoding="utf-8").read()
    shell = re.search(r"const SHELL = \[(.*?)\];", sw, re.S)
    for name in re.findall(r"'([^']+)'", shell.group(1)):
        if name == "./":
            continue
        check(f"sw.js caches -> {name}", os.path.isfile(os.path.join(WEB, name)))

    # Every element app.js looks up by id must exist in the HTML, or the page
    # throws on the first line that touches it and nothing works after.
    app = open(os.path.join(WEB, "app.js"), encoding="utf-8").read()
    ids_used = set(re.findall(r"\$\('([a-zA-Z0-9_-]+)'\)", app))
    ids_used |= set(re.findall(r"\$\('([a-zA-Z0-9_-]+)' \+ ", app))
    ids_in_html = set(re.findall(r'id="([^"]+)"', html))
    # `$('show-' + k)` style lookups leave a bare prefix behind; resolve the
    # known suffixes and drop the fragment.
    if "show-" in ids_used:
        ids_used.discard("show-")
        ids_used |= {f"show-{s}" for s in ("rays", "low", "path", "fence")}
    missing = sorted(i for i in ids_used if i not in ids_in_html)
    check("every id app.js uses exists in index.html", not missing,
          f"missing: {missing}")

    # PNG icons must really be PNGs of the size the manifest claims.
    import struct
    for size in (192, 512):
        p = os.path.join(WEB, f"icon-{size}.png")
        data = open(p, "rb").read()
        w, h = struct.unpack(">II", data[16:24])
        check(f"icon-{size}.png is a {size}x{size} PNG",
              data[:8] == b"\x89PNG\r\n\x1a\n" and (w, h) == (size, size),
              f"{w}x{h}")


def test_served():
    print("\n2. the server actually serves them")
    port = _free_port()
    srv = TankServer(SnapshotBuffer(), CommandQueue(),
                     host="127.0.0.1", port=port).start()
    base = f"http://127.0.0.1:{port}"
    want = {
        "/": "text/html",
        "/index.html": "text/html",
        "/style.css": "text/css",
        "/app.js": "javascript",
        "/sw.js": "javascript",
        "/manifest.webmanifest": None,     # mimetypes may not know this one
        "/icon.svg": "image/svg",
        "/icon-192.png": "image/png",
        "/icon-512.png": "image/png",
    }
    try:
        for path, ctype in want.items():
            try:
                with urllib.request.urlopen(base + path, timeout=5) as r:
                    body = r.read()
                    got = r.headers.get("Content-Type", "")
                ok = r.status == 200 and len(body) > 0
                if ctype:
                    ok = ok and ctype in got
                check(f"GET {path}", ok, f"{got}, {len(body)} bytes")
            except urllib.error.HTTPError as e:
                check(f"GET {path}", False, f"HTTP {e.code}")

        try:
            urllib.request.urlopen(base + "/nope.js", timeout=5)
            check("a missing file 404s", False, "it answered 200")
        except urllib.error.HTTPError as e:
            check("a missing file 404s", e.code == 404)
    finally:
        srv.stop()


def test_js_syntax():
    print("\n3. the JavaScript parses")
    node = shutil.which("node")
    if not node:
        skip("app.js parses", "node not installed")
        skip("sw.js parses", "node not installed")
        return
    for name in ("app.js", "sw.js"):
        r = subprocess.run([node, "--check", os.path.join(WEB, name)],
                           capture_output=True, text=True)
        check(f"{name} parses", r.returncode == 0,
              (r.stderr or "").strip().splitlines()[:3])


def test_js_decoder():
    print("\n4. the browser's map decoder against python's encoder")
    node = shutil.which("node")
    if not node:
        skip("app.js decodes the map identically", "node not installed")
        return

    # A map with all three cell states, an odd width, and runs that cross the
    # uint16 boundary, so the split path is exercised too.
    m = wm.WorldMap(extent_m=10.0)
    pts = []
    for t in np.arange(0, 4, 0.02):
        pts += [[t, 0, 0.2], [t, 3, 0.2], [0, t * 0.75, 0.2], [4, t * 0.75, 0.2]]
    m.import_cloud(np.array(pts), 0.07, 0.35)
    m.seed_free(2.0, 1.5)

    from webserver import _pack_map
    header = dict(m.grid_spec(), rev=m.rev, encoding="rle8", layer="plan",
                  coverage=round(m.coverage(), 4))
    packed = _pack_map(header, m.encode_rle())
    codes = m.codes()

    # THE SECOND LAYER. The observation grid travels over the same channel,
    # tagged by header.layer, and the browser has to file it separately and
    # paint its free space TRANSPARENT - otherwise the overlay is an opaque
    # second floor over the planner's map and the two-map comparison, which is
    # the whole reason both are drawn, is invisible. See CLAUDE.md 13.5.
    from ray_extractor_v2 import OccupancyGridV2, BAND_Z_MAX, BAND_Z_MIN
    from world_map import rle_encode
    g = OccupancyGridV2(z_min=BAND_Z_MIN, z_max=BAND_Z_MAX)
    band = np.array([[1.2, yy, 0.20] for yy in np.arange(-0.6, 0.62, 0.02)])
    for _ in range(6):
        g.update(band, (0.0, 0.0), 0.0)
    obs_codes = g.codes()
    obs_header = dict(g.grid_spec(), rev=7, encoding="rle8", layer="obs",
                      coverage=round(float(g.observed.mean()), 4))
    obs_packed = _pack_map(obs_header, rle_encode(obs_codes))

    # THE THIRD LAYER, and a different codec: int16 voxel indices rather than
    # run-length cells. Its silent failure is the HALF VOXEL - an index is a
    # corner and a point is a centre, and a decoder that forgets to add 0.5
    # draws the whole room 2 cm south-west of where it is, consistently, at
    # every zoom, looking entirely correct. Nothing but this comparison
    # catches that.
    from cloud_map import CloudMap, decode_vox16
    cm = CloudMap(res=0.04, min_hits=1)
    # A box with height, off-origin and partly NEGATIVE, so a sign error in
    # the int16 round trip cannot hide in the first quadrant.
    cloud_pts = []
    for xx in np.arange(-0.60, 0.61, 0.05):
        for zz in np.arange(0.0, 1.21, 0.05):
            cloud_pts += [[xx, -0.80, zz], [xx, 0.90, zz]]
    cm.add(np.array(cloud_pts, dtype=np.float32))
    c_rev, c_header, c_body = cm.delta(0)
    cloud_packed = _pack_map(c_header, c_body)
    cloud_xyz = decode_vox16(c_header, c_body)

    with tempfile.TemporaryDirectory() as d:
        pk = os.path.join(d, "packed.bin")
        ex = os.path.join(d, "cells.bin")
        opk = os.path.join(d, "obs.bin")
        oex = os.path.join(d, "obs_cells.bin")
        cpk = os.path.join(d, "cloud.bin")
        cxyz = os.path.join(d, "cloud_xyz.bin")
        open(cpk, "wb").write(cloud_packed)
        open(cxyz, "wb").write(np.ascontiguousarray(cloud_xyz,
                                                    dtype=np.float64).tobytes())
        open(pk, "wb").write(packed)
        open(ex, "wb").write(codes.astype(np.uint8).tobytes())
        open(opk, "wb").write(obs_packed)
        open(oex, "wb").write(obs_codes.astype(np.uint8).tobytes())
        r = subprocess.run(
            [node, os.path.join(HERE, "js_harness.mjs"), pk, ex, opk, oex,
             cpk, cxyz],
            capture_output=True, text=True, timeout=120)

    line = (r.stdout or "").strip().splitlines()[-1] if r.stdout.strip() else ""
    try:
        got = json.loads(line)
    except ValueError:
        check("app.js decodes the map identically", False,
              (r.stderr or r.stdout or "no output").strip()[:400])
        return
    check("app.js decodes the map identically", got.get("ok"),
          got.get("reason", ""))
    if got.get("ok"):
        check("and it decodes the full grid",
              got["cells"] == codes.size,
              f"{got['cells']} vs {codes.size}")
        obs = got.get("obs")
        check("the obs layer lands in its OWN slot, not the planner's",
              bool(obs) and obs.get("layer") == "obs",
              str(obs))
        check("and its free space is transparent, so both maps stay visible",
              bool(obs) and obs.get("cells") == obs_codes.size
              and obs.get("returns", 0) > 0,
              f"{obs.get('returns') if obs else '-'} live returns drawn")
        cl = got.get("cloud")
        check("app.js decodes the point cloud to the same METRES python does",
              bool(cl) and cl.get("worst", 1.0) < 1e-4,
              f"worst coordinate error {cl.get('worst') if cl else '-'} m")
        check("and it takes every voxel of the frame",
              bool(cl) and cl.get("n") == len(cloud_xyz),
              f"{cl.get('n') if cl else '-'} vs {len(cloud_xyz)}")
        # The height ramp and Fit both read these; an infinite box is a black
        # screen, and a zero-span one is a single-colour cloud.
        check("and it tracks the cloud's height range",
              bool(cl) and (cl.get("z1", 0) - cl.get("z0", 0)) > 1.0,
              f"z {cl.get('z0') if cl else '-'} .. {cl.get('z1') if cl else '-'}")


# ---------------------------------------------------------------------------


def _vox16c_fixtures(d):
    """Hand-build the vox16c wire format, by the contract, with no numpy.

    HAND-BUILT ON PURPOSE. The cloud encoder in cloud_map.py and the decoder
    in web/app.js are two implementations of one written contract, and a test
    that generates its fixture from one of them can only ever prove that
    implementation agrees with itself. These bytes are laid out here from the
    contract text - xyz int16 block, then rgba uint8 block, rgba starting at
    count*6 - so a frontend that agrees with them agrees with the SPEC.

    Returns a dict of path -> what it is, and writes:

      cloudc        a vox16c frame, colours on some voxels and confidence 0
                    on others, so both sides of the fallback are exercised
      cloudc_xyz    the metres those int16 indices mean, float64
      cloudc_rgba   the rgba block, raw
      cloud_dead    a later frame in the SAME epoch that appends voxels and
                    retires slots - one contiguous run, one singleton, one
                    pair - which is the case coalescing exists for
      cloud_resend  a legitimate re-send of the early slots AFTER those
                    deaths. The add stream walks over dead slots, so this is
                    the frame that would resurrect one.
      cloud_wire    a frame whose ADD block carries cloud_map's own dead row,
                    the int16 minimum in all three axes, with `dead` empty
      cloud_old     a plain vox16 frame from an older robot, in a new epoch
      cloud_built   a vox16c frame tagged as the BUILT map, which must land in
                    its own buffer and leave the live one alone
    """
    import struct

    from webserver import _pack_map

    res = 0.04
    epoch = 5
    stride = 1_000_000_000          # only has to be larger than any count here

    def xyz_block(idx):
        return b"".join(struct.pack("<3h", *v) for v in idx)

    def rgba_block(cols):
        return b"".join(struct.pack("<4B", *c) for c in cols)

    def head(**kw):
        h = {"layer": "cloud", "encoding": "vox16c", "res": res,
             "epoch": epoch, "reset": False, "dropped": 0, "full": False,
             "cuts": [], "dead": []}
        h.update(kw)
        h["rev"] = h["epoch"] * stride + h["base"] + h["count"]
        return h

    # Off-origin and partly NEGATIVE in every axis, so a sign error in the
    # int16 round trip cannot hide in the first quadrant.
    idx_a = [(-40 + i * 7, 12 - i * 3, i * 2 - 9) for i in range(24)]
    # Every third voxel has confidence 0: no camera has seen it, and it must
    # come out on the height ramp rather than as its own black rgb.
    cols_a = [(0, 0, 0, 0) if i % 3 == 0 else (30 + i * 9, 200 - i * 5,
                                               60 + i * 3, 180 + i)
              for i in range(24)]
    ha = head(base=0, count=len(idx_a), total=len(idx_a), live=len(idx_a))
    body_a = xyz_block(idx_a) + rgba_block(cols_a)

    idx_b = [(200 + i, -30 - i, 5 + i) for i in range(10)]
    cols_b = [(10, 20, 30, 255) for _ in idx_b]
    dead = [2, 3, 4, 9, 17, 18]
    hb = head(base=len(idx_a), count=len(idx_b), total=len(idx_a) + len(idx_b),
              live=len(idx_a) + len(idx_b) - len(dead), dead=dead)
    body_b = xyz_block(idx_b) + rgba_block(cols_b)

    # The same early slots again, after the deaths. Legitimate: a client that
    # reconnected mid-epoch is sent the tail from wherever its cursor was.
    hr = head(base=0, count=len(idx_a), total=len(idx_a) + len(idx_b),
              live=len(idx_a) + len(idx_b) - len(dead))
    body_r = body_a

    # THE WIRE'S OWN DEAD ROW. A slot can die before every client has been
    # sent it, and the client indexes by slot, so cloud_map cannot skip the
    # row: it writes the int16 MINIMUM into all three axes. Decoded that is a
    # point 1310 m away, and a frontend that takes it at face value uploads
    # it, draws it, and folds it into the height range - which flattens the
    # ramp over the whole room and sends Fit to a box a kilometre wide.
    # `dead` is empty here on purpose: the retirement list is capped per
    # frame, so a sentinel row legitimately arrives before its slot is named.
    idx_w = [(300 + i, 40 + i, 9 + i) for i in range(6)]
    idx_w[2] = idx_w[3] = (-32768, -32768, -32768)
    # ...and one REAL voxel sitting at the int16 floor in a single axis. The
    # encoder accepts an index of exactly -32768, so this is a return at the
    # far edge of the map, not a marker, and a frontend that tests any axis
    # rather than all three deletes it.
    idx_w[4] = (-32768, 500, 10)
    cols_w = [(0, 0, 0, 0) for _ in idx_w]
    hw = head(base=len(idx_a) + len(idx_b), count=len(idx_w),
              total=len(idx_a) + len(idx_b) + len(idx_w),
              live=len(idx_a) + len(idx_b) + len(idx_w) - len(dead) - 2)
    body_w = xyz_block(idx_w) + rgba_block(cols_w)

    idx_o = [(i - 4, i * 2, i) for i in range(8)]
    ho = head(encoding="vox16", epoch=epoch + 1, reset=True, base=0,
              count=len(idx_o), total=len(idx_o), live=len(idx_o))
    ho.pop("dead")                       # an older robot sends no such field
    body_o = xyz_block(idx_o)

    idx_t = [(i * 3, i * 5, i) for i in range(12)]
    cols_t = [(200, 100, 50, 255) for _ in idx_t]
    ht = head(base=0, count=len(idx_t), total=len(idx_t), live=len(idx_t),
              epoch=1)
    ht["source"] = "built"
    ht["built_at"] = 1756000000        # seconds, the unit this project logs in
    body_t = xyz_block(idx_t) + rgba_block(cols_t)

    paths = {}
    for name, (h, b) in {"cloudc": (ha, body_a),
                         "cloud_dead": (hb, body_b),
                         "cloud_resend": (hr, body_r),
                         "cloud_wire": (hw, body_w),
                         "cloud_old": (ho, body_o),
                         "cloud_built": (ht, body_t)}.items():
        p = os.path.join(d, name + ".bin")
        open(p, "wb").write(_pack_map(h, b))
        paths[name] = p

    # The metres those indices mean. The half voxel is the whole of the
    # contract with the decoder: an index is a CORNER and a point is a CENTRE.
    p = os.path.join(d, "cloudc_xyz.bin")
    open(p, "wb").write(b"".join(
        struct.pack("<3d", *[(v + 0.5) * res for v in vox]) for vox in idx_a))
    paths["cloudc_xyz"] = p
    p = os.path.join(d, "cloudc_rgba.bin")
    open(p, "wb").write(rgba_block(cols_a))
    paths["cloudc_rgba"] = p
    paths["_header"] = ha
    paths["_body"] = body_a
    paths["_xyz"] = [[(v + 0.5) * res for v in vox] for vox in idx_a]
    return paths


def test_js_cloud():
    """vox16c, the colour fallback, and DELETIONS, in the real app.js.

    Three claims, and the middle one is the new hazard. The cloud protocol
    stopped being append-only, and a voxel the robot has deleted that is still
    on screen looks exactly like one it still holds: there is nothing else in
    this stack that would notice.
    """
    print("\n5. the point cloud: colour, and deletions")
    node = shutil.which("node")
    if not node:
        skip("the vox16c cloud decoder and deletions", "node not installed")
        return
    with tempfile.TemporaryDirectory() as d:
        f = _vox16c_fixtures(d)
        r = subprocess.run(
            [node, os.path.join(HERE, "js_cloud.mjs"),
             f["cloudc"], f["cloudc_xyz"], f["cloudc_rgba"],
             f["cloud_dead"], f["cloud_old"], f["cloud_built"],
             f["cloud_resend"], f["cloud_wire"]],
            capture_output=True, text=True, timeout=120)
        line = (r.stdout or "").strip().splitlines()[-1] if r.stdout.strip() else ""
        try:
            got = json.loads(line)
        except ValueError:
            check("the cloud harness ran", False,
                  (r.stderr or r.stdout or "no output").strip()[:400])
            return
        for name, passed, detail in got.get("checks", []):
            check(name, passed, detail)

        # THE OTHER HALF OF THE CROSS-LANGUAGE PAIR, once python can decode
        # its own new encoding. Skipped rather than faked while it cannot:
        # a check that quietly does nothing is worse than one that says so.
        import cloud_map
        src = open(cloud_map.__file__, encoding="utf-8").read()
        if "vox16c" not in src:
            skip("python decodes vox16c too",
                 "cloud_map.py has no vox16c support yet")
            return
        xyz = cloud_map.decode_vox16(f["_header"], f["_body"])
        want = f["_xyz"]
        ok = len(xyz) == len(want) and all(
            abs(float(xyz[i][j]) - want[i][j]) < 1e-6
            for i in range(len(want)) for j in range(3))
        check("python decodes the same vox16c bytes to the same metres", ok,
              f"{len(xyz)} vs {len(want)} points")


# ---------------------------------------------------------------------------

def test_js_camera():
    """The cloud view's camera and crop geometry, run under node.

    Separate from the decoder harness because it is a different kind of claim.
    The decoder asks whether two implementations of one binary format agree;
    this asks whether the projection, the tap ray and the CROP PLANES agree
    with each other - and the crop planes delete points, so a sign error there
    removes the half of the room the operator meant to keep, with no undo that
    brings a point back.
    """
    print("\n6. the cloud camera and the crop volume")
    # Same rule as the decoder harness: the Jetson has no node and does not
    # need one, so this SKIPS there rather than failing. It runs where the
    # code is written, which is where it can be acted on.
    node = shutil.which("node")
    if not node:
        skip("the cloud camera and crop volume", "node not installed")
        return
    r = subprocess.run([node, os.path.join(HERE, "js_camera.mjs")],
                       capture_output=True, text=True, timeout=120)
    line = (r.stdout or "").strip().splitlines()[-1] if r.stdout.strip() else ""
    try:
        got = json.loads(line)
    except ValueError:
        check("the camera harness ran", False,
              (r.stderr or r.stdout or "no output").strip()[:400])
        return
    if got.get("reason"):
        check("the camera harness set the canvas up", False, got["reason"])
    for name, passed, detail in got.get("checks", []):
        check(name, passed, detail)

    # THE CROSS-LANGUAGE HALF, and it is the one that matters most here. The
    # browser builds the crop planes and the ROBOT deletes by them, so this is
    # the same shape of hazard as the RLE and vox16 codecs: one piece of
    # geometry with two implementations. A flipped sign does not draw wrongly
    # - it deletes the complement, the half of the room the operator meant to
    # keep, and nothing brings a deleted point back.
    cross = got.get("cross") or {}
    if not cross.get("points"):
        check("the harness produced a cross-language fixture", False, str(cross))
        return
    from cloud_map import parse_planes, _inside
    planes = parse_planes(cross["planes"])
    pts = np.asarray(cross["points"], dtype=np.float64)
    got_in = _inside(planes, pts)
    want_in = np.asarray(cross["inside"], dtype=bool)
    n_in = int(want_in.sum())
    check("python's cut agrees with the browser's rectangle, point for point",
          bool((got_in == want_in).all()),
          f"{int((got_in != want_in).sum())} of {pts.shape[0]} disagree")
    check("and the fixture actually straddles the boundary",
          0 < n_in < pts.shape[0], f"{n_in} inside of {pts.shape[0]}")

    # Normalising must not change WHICH points are inside - only the scale of
    # the numbers - or the server would be deleting by a different volume than
    # the one the operator drew.
    raw = np.asarray(cross["planes"], dtype=np.float64)
    check("and normalising the planes on arrival does not move the volume",
          bool((_inside(raw, pts) == got_in).all()))


# ---------------------------------------------------------------------------

def test_js_immersive():
    """The "fill the screen" button, run under node against the real app.js.

    It has to take BOTH chromes - the browser's tabs and URL bar through the
    Fullscreen API, and the console's own rail and bar through a class - and
    half of it working looks exactly like all of it working from anywhere else:
    a rail still eating a third of a tablet, or a URL bar still sitting over a
    map that fills the screen.

    The case worth the harness is the RELOAD. The layout is stored and comes
    back; the full screen cannot, because no page may enter one without a user
    gesture. So the next tap has to mean "take the browser chrome too" rather
    than "undo the layout", and asking for a full screen at load time - which
    the first version of this did - leaves the console believing it is in one
    when the browser has refused.
    """
    print("\n7. fill the screen")
    node = shutil.which("node")
    if not node:
        skip("the immersive toggle", "node not installed")
        return
    r = subprocess.run([node, os.path.join(HERE, "js_immersive.mjs")],
                       capture_output=True, text=True, timeout=120)
    line = (r.stdout or "").strip().splitlines()[-1] if r.stdout.strip() else ""
    try:
        got = json.loads(line)
    except ValueError:
        check("the immersive harness ran", False,
              (r.stderr or r.stdout or "no output").strip()[:400])
        return
    if got.get("reason"):
        check("the immersive harness ran to the end", False, got["reason"][:400])
    for name, passed, detail in got.get("checks", []):
        check(name, passed, detail)


def test_immersive_css():
    """Nothing that stops the tank may be hidden by an immersive rule.

    This reads the RULE SET, not a comment, which is as close to behavioural as
    a stylesheet gets here: nothing in this harness applies CSS, so the only
    alternative is trusting the class list. Two things are worth pinning. The
    mode strip and the STOP button must survive the mode, because this is the
    view an operator would leave up while driving and hiding either puts the
    tank one tap further from stopping. And the mode has to DO something: a set
    of rules that matches nothing looks identical to a working one from here.
    """
    print("\n8. the immersive rules")
    css = open(os.path.join(WEB, "style.css"), encoding="utf-8").read()
    rules = re.findall(r"([^{}]+)\{([^{}]*)\}", css)
    imm = [(sel.strip(), body) for sel, body in rules if "immersive" in sel]
    check("the immersive rules exist at all", len(imm) >= 5, f"{len(imm)} rules")

    # .fsbtn is guarded too: hiding the way OUT strands the operator in a
    # layout that has no joystick in it.
    guarded = (".estop", ".modes", ".mode", ".fsbtn", "#btn-fs", "#estop")
    gone = [sel for sel, body in imm
            if re.search(r"display\s*:\s*none", body)
            and any(g in sel for g in guarded)]
    check("no immersive rule hides the STOP, the mode strip or the way out",
          not gone, "; ".join(gone))

    for want in (".rail", ".tabs"):
        check(f"and it does collapse {want}",
              any(want in sel and re.search(r"display\s*:\s*none", body)
                  for sel, body in imm),
              " ".join(sel for sel, _ in imm)[:200])

    # Both bar buttons must ship HIDDEN. Each is unhidden by app.js only once
    # the thing behind it exists - the handler for one, the browser's own
    # install offer for the other - and a button that is present before that
    # is a control that does nothing when pressed. The node harness cannot see
    # this: it stubs the DOM rather than parsing the markup.
    html = open(os.path.join(WEB, "index.html"), encoding="utf-8").read()
    for bid in ("btn-fs", "btn-install"):
        tag = re.search(r"<button[^>]*id=\"%s\"[^>]*>" % bid, html, re.S)
        check(f"{bid} ships hidden in the markup",
              bool(tag) and "hidden" in tag.group(0),
              (tag.group(0)[:120] if tag else "no such button"))


def main() -> int:
    print("=" * 68)
    print("frontend tests")
    print("=" * 68)
    test_assets_exist()
    test_served()
    test_js_syntax()
    test_js_decoder()
    test_js_cloud()
    test_js_camera()
    test_js_immersive()
    test_immersive_css()
    print("\n" + "=" * 68)
    if SKIPPED:
        print(f"{len(SKIPPED)} skipped: {', '.join(SKIPPED)}")
    if FAILED:
        print(f"{len(FAILED)} FAILED:")
        for name in FAILED:
            print(f"  - {name}")
        return 1
    print("all checks passed")
    return 0


def test_all():
    assert main() == 0


if __name__ == "__main__":
    raise SystemExit(main())
