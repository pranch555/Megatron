"""test_splat_viewer.py - the gaussian splat viewer in web/splat.js.

There are three kinds of claim in that module and they need three different
kinds of check, which is why this file is not one big harness:

  1  THE FORMAT. A binary PLY written by a 3DGS trainer is decoded by hand
     written JavaScript. Two implementations of one binary format in two
     languages is this project's classic silently-wrong pairing (CLAUDE.md
     13.7, 15.7): a wrong stride or a forgotten exp() on the scales does not
     error, it renders a plausible room that is not the room. So python
     writes a PLY with values it computed independently and the JS has to
     land on the same numbers.

  2  THE MATHS. The covariance projection is the only piece of this that has
     to be right every frame and cannot be seen to be wrong: a sheared
     ellipse reads as a bad reconstruction, not as a bad renderer. It is
     checked in JS against finite differences of the real pixel projection
     AND against a Monte Carlo of the actual projected cloud, neither of
     which shares a line with the code under test.

  3  THE CONSTRAINTS. No CDN, no build step, no module loader, and every
     refusal has to be a sentence rather than a black rectangle. Those are
     checked here in python, against the file, because they are properties of
     the deployment rather than of the arithmetic.

(1) and (2) need node, which the Jetson does not have and does not need - the
browser is the runtime there. Without node they are SKIPPED and say so.

Run:  python tests/test_splat_viewer.py
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WEB = os.path.join(ROOT, "web")

FAILED: list[str] = []
SKIPPED: list[str] = []


def check(name, cond, detail=""):
    if cond:
        print(f"  ok    {name}")
    else:
        FAILED.append(name)
        print(f"  FAIL  {name}  {detail}")


def skip(name, why):
    SKIPPED.append(name)
    print(f"  skip  {name}  ({why})")


# ---------------------------------------------------------------------------
# The fixture, and the reference numbers, computed here in numpy.
#
# The property ORDER is deliberately awkward: normals before the colour, three
# f_rest_ bands in the middle, opacity after the colour and the rotation last.
# A real export from the reference trainer carries 62 properties in an order
# no viewer should assume, and a parser that reads by position instead of by
# NAME passes on a tidy fixture and decodes noise on a real file.
# ---------------------------------------------------------------------------

SH_C0 = 0.28209479177387814

PROPS = [
    "x", "y", "z",
    "nx", "ny", "nz",
    "f_dc_0", "f_dc_1", "f_dc_2",
    "f_rest_0", "f_rest_1", "f_rest_2",
    "opacity",
    "scale_0", "scale_1", "scale_2",
    "rot_0", "rot_1", "rot_2", "rot_3",
]


def _fields(n: int) -> dict[str, np.ndarray]:
    """Deterministic, and spread over the ranges that actually break things."""
    rng = np.random.default_rng(20260905)
    f = {}
    f["x"] = rng.uniform(-4.0, 6.0, n)
    f["y"] = rng.uniform(-3.0, 3.0, n)
    f["z"] = rng.uniform(0.0, 2.6, n)
    for k in ("nx", "ny", "nz"):
        f[k] = rng.normal(0, 1, n)
    for k in ("f_dc_0", "f_dc_1", "f_dc_2"):
        # Past +-1/(2*C0) the colour saturates, and the clamp is worth
        # exercising on both sides: an unclamped viewer wraps to the
        # complementary colour, which looks like a channel swap.
        f[k] = rng.uniform(-2.2, 2.2, n)
    for k in ("f_rest_0", "f_rest_1", "f_rest_2"):
        f[k] = rng.normal(0, 0.4, n)
    f["opacity"] = rng.uniform(-6.0, 6.0, n)       # logit
    for k in ("scale_0", "scale_1", "scale_2"):
        f[k] = rng.uniform(-6.0, -1.5, n)          # log metres: 2 mm to 22 cm
    q = rng.normal(0, 1, (n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    for i in range(4):
        f[f"rot_{i}"] = q[:, i]
    return f


def _expected(f: dict[str, np.ndarray]):
    """Centres, covariances and colours, derived here and nowhere else.

    Computed from the float32 values the FILE will actually carry, not from
    the float64 the generator drew. The file is the contract; comparing the
    decoder against numbers the file does not contain measures the PLY's own
    storage precision and calls it a decoder error, and on the off-diagonal
    covariance entries - which pass through zero - that shows up as a large
    relative disagreement about nothing at all.
    """
    f = {k: v.astype(np.float32).astype(np.float64) for k, v in f.items()}
    n = len(f["x"])
    pos = np.stack([f["x"], f["y"], f["z"]], axis=1)

    s = np.exp(np.stack([f["scale_0"], f["scale_1"], f["scale_2"]], axis=1))
    w, x, y, z = (f["rot_0"], f["rot_1"], f["rot_2"], f["rot_3"])
    nq = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / nq, x / nq, y / nq, z / nq
    R = np.empty((n, 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    M = R * s[:, None, :]                       # column i of R scaled by s_i
    S = M @ np.transpose(M, (0, 2, 1))
    cov = np.stack([S[:, 0, 0], S[:, 0, 1], S[:, 0, 2],
                    S[:, 1, 1], S[:, 1, 2], S[:, 2, 2]], axis=1)

    def to8(v):
        # The same rounding the module uses: clamp into 0..255 first, then
        # floor(v + 0.5). Rounding before clamping differs on the boundary.
        return np.floor(np.clip(v, 0.0, 255.0) + 0.5).astype(np.uint8)

    rgba = np.empty((n, 4), dtype=np.uint8)
    for i in range(3):
        rgba[:, i] = to8((0.5 + SH_C0 * f[f"f_dc_{i}"]) * 255.0)
    rgba[:, 3] = to8((1.0 / (1.0 + np.exp(-f["opacity"]))) * 255.0)
    return pos, cov, rgba


def _write_ply(path, f, props=PROPS, ascii_mode=False, truncate_bytes=0):
    n = len(f["x"])
    fmt = "ascii" if ascii_mode else "binary_little_endian"
    head = ["ply", f"format {fmt} 1.0", f"element vertex {n}"]
    head += [f"property float {p}" for p in props]
    head += ["end_header", ""]
    blob = "\n".join(head).encode("ascii")
    if ascii_mode:
        rows = []
        for i in range(n):
            # repr keeps every bit of the float64, so the ascii path is
            # compared against the binary one on identical values rather than
            # on whatever a %g would have kept.
            rows.append(" ".join(repr(float(f[p][i])) for p in props))
        body = ("\n".join(rows) + "\n").encode("ascii")
    else:
        arr = np.stack([f[p] for p in props], axis=1).astype("<f4")
        body = arr.tobytes()
    if truncate_bytes:
        body = body[:-truncate_bytes]
    with open(path, "wb") as fh:
        fh.write(blob + body)
    return path


# ---------------------------------------------------------------------------


def test_module_constraints():
    """No CDN, no build step, no module loader, no dashes.

    Every one of these is a deployment property rather than an arithmetic one,
    so it is checked against the file. The console is served by python's own
    http.server over a LAN that may have no route to the internet, and a
    module that reaches for a CDN works on the desk and fails in the room.
    """
    print("\n1. the module is servable as-is over a LAN with no internet")
    path = os.path.join(WEB, "splat.js")
    check("web/splat.js exists", os.path.isfile(path))
    if not os.path.isfile(path):
        return
    src = open(path, encoding="utf-8").read()

    # Any absolute URL at all. The one legitimate reason to have one would be
    # a documentation link, and a comment is not worth the risk of a fetch.
    urls = re.findall(r"https?://[^\s\"'`)]+", src)
    check("no absolute URL anywhere, so nothing can be fetched off the LAN",
          not urls, "; ".join(urls[:3]))

    # A classic script, like app.js. An `import` or an `export` makes it a
    # module, which changes how the browser loads it and would need index.html
    # to say type="module" - a build-step-shaped decision by the back door.
    check("no import/export/require: it is a classic script like app.js",
          not re.search(r"^\s*(import|export)\s", src, re.M)
          and "require(" not in src)

    # CLAUDE.md section 1: hyphens only, including inside comments.
    # Written as escapes so this file passes its own rule too.
    bad = [c for c in src if c in "\u2013\u2014"]
    check("no em-dashes or en-dashes", not bad, f"{len(bad)} found")

    # The failure paths have to be sentences. Grepping for the strings is a
    # weak check on its own and is labelled as one; the node harness below is
    # what actually calls statusText and reads the answer.
    for want in ("No splat reconstruction loaded", "no WebGL2"):
        check(f"a refusal message for {want!r} exists at all (grep)",
              want in src)

    # ONE sort, shared with the worker by construction. Two copies is two
    # sorts that drift, and the drifted one only runs in the browser.
    check("the worker is built from the sort function's own source",
          "splatSort.toString()" in src)

    node = shutil.which("node")
    if not node:
        skip("splat.js parses", "node not installed")
        return
    r = subprocess.run([node, "--check", path], capture_output=True, text=True)
    check("splat.js parses", r.returncode == 0,
          (r.stderr or "").strip()[:300])


def test_js_splat():
    """The parser, the covariance maths, the sort and the GL path, under node.

    Run in the SAME vm context as the real web/app.js, so the camera check is
    against the matrix app.js actually hands its point shader rather than
    against a second derivation that agrees with itself.
    """
    print("\n2. the PLY decoder, the projection and the sort")
    node = shutil.which("node")
    if not node:
        skip("the splat parser, projection and sort", "node not installed")
        return

    n = 96
    f = _fields(n)
    pos, cov, rgba = _expected(f)
    with tempfile.TemporaryDirectory() as d:
        ply = _write_ply(os.path.join(d, "fixture.ply"), f)
        asc = _write_ply(os.path.join(d, "fixture_ascii.ply"), f,
                         ascii_mode=True)
        # opacity removed: the one property whose absence a viewer could most
        # plausibly paper over with a default, and doing so renders a room
        # that is wrong everywhere and says nothing.
        no_op = _write_ply(os.path.join(d, "no_opacity.ply"), f,
                           props=[p for p in PROPS if p != "opacity"])
        trunc = _write_ply(os.path.join(d, "truncated.ply"), f,
                           truncate_bytes=37)
        p_pos = os.path.join(d, "pos.f64")
        p_cov = os.path.join(d, "cov.f64")
        p_rgb = os.path.join(d, "rgba.u8")
        pos.astype("<f8").tofile(p_pos)
        cov.astype("<f8").tofile(p_cov)
        rgba.tofile(p_rgb)

        r = subprocess.run(
            [node, os.path.join(HERE, "js_splat.mjs"), ply, p_pos, p_cov,
             p_rgb, asc, no_op, trunc],
            capture_output=True, text=True, timeout=300)
        line = (r.stdout or "").strip().splitlines()[-1] if r.stdout.strip() else ""
        try:
            got = json.loads(line)
        except ValueError:
            check("the splat harness ran", False,
                  (r.stderr or r.stdout or "no output").strip()[:600])
            return
        for name, passed, detail in got.get("checks", []):
            check(name, passed, detail)

        perf = got.get("perf", {})
        if perf:
            print("\n   measured on this machine:")
            for k in sorted(perf):
                v = perf[k]
                print(f"     {k:<22} {v if isinstance(v, str) else round(v, 4)}")

        # THE CROSS-LANGUAGE HALF, from this side. The harness proved the JS
        # agrees with these arrays; this proves the arrays are not degenerate,
        # because two implementations agreeing on all-zeros is not evidence
        # about either of them.
        check("the fixture covariances are non-degenerate",
              bool((cov[:, 0] > 0).all() and (cov[:, 3] > 0).all()
                   and (cov[:, 5] > 0).all()))
        check("and the fixture exercises both ends of the colour clamp",
              bool((rgba[:, :3] == 0).any() and (rgba[:, :3] == 255).any()),
              f"min {rgba[:, :3].min()}, max {rgba[:, :3].max()}")
        check("and both ends of the opacity sigmoid",
              bool(rgba[:, 3].min() < 10 and rgba[:, 3].max() > 245),
              f"{rgba[:, 3].min()}..{rgba[:, 3].max()}")


def test_scale_is_logarithmic():
    """The single most consequential convention in the whole file.

    The reference exporter writes scales as natural logarithms. Nothing in the
    numbers says so: exp(-5) metres and -5 metres are both syntactically fine,
    and a viewer that skips the exp draws a room made of dust while a viewer
    that applies it twice draws one made of fog. This pins the range the
    fixture covers so the check above is meaningful, and it records the
    derivation next to the number the way CLAUDE.md 13.6b asks.
    """
    print("\n3. the log-scale convention, stated in numbers")
    f = _fields(64)
    lo, hi = float(np.exp(f["scale_0"]).min()), float(np.exp(f["scale_0"]).max())
    check("exp(scale) lands in the millimetre-to-decimetre range a room needs",
          0.001 < lo and hi < 0.5, f"{lo * 1000:.1f} mm to {hi * 100:.1f} cm")
    # And the counterfactual, which is what makes it a check rather than a
    # restatement: taken raw, the same numbers are NEGATIVE metres, which
    # cannot be a standard deviation at all.
    check("and the same numbers taken raw are negative, so the convention "
          "is not optional", bool((f["scale_0"] < 0).all()))


def test_shader_transcription():
    """The one thing node cannot execute, named honestly rather than skipped.

    The vertex shader is a transcription of projectCov2D, which IS tested. The
    GLSL cannot be run here, so what is checkable is that the transcription
    still has the same shape: the same terms, in the same order, with the
    Jacobian's two off-diagonal entries present. This is a grep and a grep
    tests the prose (CLAUDE.md 14.10), so it is worth exactly what it costs -
    it catches a shader edited into something that no longer computes the same
    quantity, and it cannot catch a sign.
    """
    print("\n4. the shader still transcribes the tested maths (weak, by "
          "construction)")
    src = open(os.path.join(WEB, "splat.js"), encoding="utf-8").read()
    m = re.search(r"const SPLAT_VS = `(.*?)`;", src, re.S)
    check("the vertex shader source is present", bool(m))
    if not m:
        return
    vs = m.group(1)
    for want, why in [
        ("#version 300 es", "WebGL2, which is what texelFetch needs"),
        ("uFocal / t", "the f/t term of the Jacobian"),
        # The Jacobian's depth terms, on the CLAMPED off-axis position. They
        # read cxy rather than vpos because the ratio vx/t must be limited to
        # about 1.3x the frustum before the linearisation is built: without
        # that, 5.5% of visible gaussians in a real 242k reconstruction
        # projected to an ellipse wider than half the screen, up to 1.2e8
        # pixels, and the view washed out to flat colour.
        ("uFocal * cxy.x / (t * t)", "the x depth term of the Jacobian"),
        ("uFocal * cxy.y / (t * t)", "the y depth term of the Jacobian"),
        ("clamp(rt, -lim, lim)", "the frustum clamp the Jacobian needs"),
        ("uMaxPx2", "the cull for splats that would swallow the viewport"),
        ("uLowpass", "the sub-pixel low pass"),
        ("mat3(uView)", "the view rotation W"),
        ("gl_VertexID", "the four corner quad"),
    ]:
        check(f"the shader still carries {why}", want in vs, want)

    fs = re.search(r"const SPLAT_FS = `(.*?)`;", src, re.S)
    check("the fragment shader source is present", bool(fs))
    if fs:
        # Premultiplied output is load bearing: the blend is (ONE,
        # ONE_MINUS_SRC_ALPHA), and a straight-alpha fragment paired with it
        # renders a room that is subtly too bright at every overlap.
        check("the fragment output is premultiplied, matching the blend",
              "vCol.rgb * a" in fs.group(1))
        check("and a fragment below one 8-bit level is discarded",
              "uAlphaMin" in fs.group(1))


def test_integration_note_is_honest():
    """The module stays side-effect free, and the host wiring is COMPLETE.

    This group was written while splat.js was being built alongside the
    console by another pair of hands, and it then asserted the opposite -
    that app.js and index.html were UNTOUCHED - because a module that quietly
    patches its host is the version of that hazard which surfaces as a merge
    conflict at the worst moment. The module has since been wired in
    deliberately, so the property worth defending flipped: splat.js must
    still take over nothing by itself, and the host must now reference it in
    every place it needs to.

    HALF-WIRED IS THE FAILURE MODE THIS CATCHES. A canvas with no resize, a
    script tag with no toggle, or a service worker still caching .ply files
    all leave a console that looks correct and misbehaves only later - which
    is this project's most expensive shape of bug (CLAUDE.md 13.7 item 4).
    """
    print("\n5. the module is side-effect free, and the wiring is complete")
    app = open(os.path.join(WEB, "app.js"), encoding="utf-8").read()
    html = open(os.path.join(WEB, "index.html"), encoding="utf-8").read()
    css = open(os.path.join(WEB, "style.css"), encoding="utf-8").read()
    sw = open(os.path.join(WEB, "sw.js"), encoding="utf-8").read()

    check("index.html loads splat.js BEFORE app.js, or the lazy create call "
          "finds no global",
          "splat.js" in html and "app.js" in html
          and html.index("splat.js") < html.index('src="app.js"'))
    check("and it carries the canvas, the toggle and the file input",
          all(t in html for t in ('id="splat-canvas"', 'id="cloud-splat"',
                                  'id="splat-file"')))
    check("style.css gives the splat canvas the point cloud's slot",
          "#splat-canvas" in css)
    for what, needle in (
            ("creates the viewer lazily", "Splat.create"),
            ("draws it from the split camera", "camViewProj"),
            ("resizes its canvas with the window", "splatCanvas.width"),
            ("checks the two cameras agree", "checkMatrices"),
            ("parses a chosen file", "Splat.parsePly")):
        check(f"app.js {what}", needle in app, needle)

    # THE ONE THAT WOULD BITE MONTHS LATER. sw.js caches every successful GET;
    # a .ply is hundreds of megabytes, so without this the browser either
    # blows its storage quota or evicts the shell to make room, and the
    # console stops opening offline.
    check("sw.js REFUSES to cache a .ply, and still caches the shell",
          ".ply" in sw and "splat.js" in sw)
    check("and its cache version was bumped, or a phone keeps the old shell",
          "tank-console-v3-5" not in sw)
    src = open(os.path.join(WEB, "splat.js"), encoding="utf-8").read()
    # It may READ globalThis to publish its API. It must not write into the
    # console's own state, take over an element, or install a listener,
    # because every one of those is a side effect an integrator did not ask
    # for and would have to find by bisection.
    for bad in ("document.getElementById", "addEventListener",
                "requestAnimationFrame"):
        check(f"and it does not {bad} on its own", bad not in src)
    check("it publishes exactly one global", src.count("globalThis.Splat") == 1)


def main() -> int:
    print("=" * 68)
    print("splat viewer tests")
    print("=" * 68)
    test_module_constraints()
    test_js_splat()
    test_scale_is_logarithmic()
    test_shader_transcription()
    test_integration_note_is_honest()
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
