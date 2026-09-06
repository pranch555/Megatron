"""test_camera_capture.py - the D455 capture settings, without a D455.

    cd /mnt/ssd/Megatron
    /mnt/ssd/tank_venv/bin/python tests/test_camera_capture.py

WHAT IS TESTED HERE AND WHAT IS NOT, said first because CLAUDE.md 27.6c is
the record of 70 checks passing green about a socket option that does not
exist, purely because no test ever opened a socket:

    TESTED   the arithmetic and the decisions - the exposure unit deduction,
             the mains snap, the environment override, WHICH options get
             written and in which order, and that an empty config writes
             NOTHING AT ALL.
    NOT TESTED  that a real D455 accepts them. `RealSenseSource.__init__` is
             never called here; the latch is exercised against a fake sensor
             that behaves like the UVC one (integer steps, 100 us units).
             `measure_camera_capture.py --phase def` is what checks the
             device, and it needs the camera to itself.

The one that matters most is "an empty config writes nothing". Every drive so
far ran with the camera doing whatever it powers up doing, and a capture
option that quietly starts being applied to the DRIVING path is exactly the
shape of silent killer this project has ten of.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pi_camera_node as P

results = []


def check(msg, ok, detail=""):
    results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
    if detail:
        print(f"         {detail}")


# --------------------------------------------------------------------------
# a stand-in for the colour sensor, which behaves the way the UVC one does
# --------------------------------------------------------------------------

class FakeRange:
    def __init__(self, mn, mx, step, default):
        self.min, self.max, self.step, self.default = mn, mx, step, default


class FakeSensor:
    """Integer-valued options with ranges, and a log of every write.

    The exposure range is 1..10000, which is what a UVC colour sensor
    advertises and which means its unit is 100 us. Getting that wrong is a
    factor of 100 on the shutter, so it is what the fake models.
    """

    def __init__(self, with_ae_limit: bool = False):
        # WITHOUT the auto exposure limit by default, because that is what the
        # real D455's RGB Camera measured as on 2026-09-05: the Stereo Module
        # has `auto_exposure_limit` 1..200000 with a toggle and the colour
        # sensor has NEITHER OPTION. A fake that offered it would test a
        # camera nobody has.
        self.vals = {
            "exposure": 166.0,          # UVC units of 100 us -> 16.6 ms
            "gain": 64.0,
            "white_balance": 4600.0,
            "enable_auto_exposure": 1.0,
            "enable_auto_white_balance": 1.0,
            "auto_exposure_priority": 1.0,
            "power_line_frequency": 3.0,
        }
        if with_ae_limit:
            self.vals["auto_exposure_limit"] = 10000.0
            self.vals["auto_exposure_limit_toggle"] = 0.0
        self.ranges = {
            "exposure": FakeRange(1, 10000, 1, 166),
            "auto_exposure_limit": FakeRange(1, 10000, 1, 10000),
            "gain": FakeRange(0, 128, 1, 64),
            "white_balance": FakeRange(2800, 6500, 10, 4600),
        }
        self.writes = []

    def supports(self, opt):
        return opt in self.vals

    def get_option(self, opt):
        return self.vals[opt]

    def set_option(self, opt, v):
        r = self.ranges.get(opt)
        if r is not None:
            v = min(max(float(v), r.min), r.max)
            v = round(v / r.step) * r.step          # the device quantises
        self.vals[opt] = float(v)
        self.writes.append((opt, float(v)))

    def get_option_range(self, opt):
        return self.ranges.get(opt, FakeRange(0, 1, 1, 0))


class FakeColourFrame:
    def __init__(self, level):
        self._a = np.full((8, 8, 3), int(round(level)), np.uint8)

    def get_data(self):
        return self._a


class FakeFrameSet:
    def __init__(self, level):
        self._c = FakeColourFrame(level)

    def get_color_frame(self):
        return self._c


class FakePipe:
    """A camera whose PICTURE is right and whose option readback LIES.

    That is not an invention, it is what the D455 measured as on 2026-09-05
    (firmware 5.17.3.10, Jetson): with auto exposure on, the image settled at
    mean luma 114.2 while `get_option(exposure)` still read 167 and
    `get_option(gain)` still read 64 - and setting those same two values by
    hand produced luma 32.1. A fake that let the readback tell the truth would
    make the latch look correct while the shipping one froze the room 3.6x
    dark, which is the exact failure this fake exists to catch.

    Manual brightness is monotone in exposure and in gain, which is the only
    property the search needs and which the real table has:

        exposure    gain 16   gain 64   gain 128
         4.0 ms       6.4      11.1      43.3
        33.0 ms      36.0      48.9     135.0
    """

    AUTO_LUMA = 114.2

    def __init__(self, sensor):
        self.frames = 0
        self.sensor = sensor

    def _level(self):
        if self.sensor.vals.get("enable_auto_exposure", 0.0) >= 1.0:
            return self.AUTO_LUMA
        e_us = self.sensor.vals["exposure"] * 100.0    # UVC units
        g = self.sensor.vals["gain"]
        return min(255.0, 0.0012 * e_us * (1.0 + g / 32.0))

    def wait_for_frames(self, timeout_ms=2000):
        self.frames += 1
        return FakeFrameSet(self._level())


class FakeRs:
    """`rs.option.<name>` as the plain string, which is all the code uses it
    for. A real enum would test pyrealsense2 rather than this file."""

    class option:
        pass


for _n in ("exposure", "gain", "white_balance", "enable_auto_exposure",
           "enable_auto_white_balance", "auto_exposure_priority",
           "auto_exposure_limit", "auto_exposure_limit_toggle",
           "power_line_frequency"):
    setattr(FakeRs.option, _n, _n)


def build(cap, with_ae_limit: bool = False, log=None):
    """A RealSenseSource with everything faked except the code under test."""
    src = object.__new__(P.RealSenseSource)
    src.rs = FakeRs
    sensor = FakeSensor(with_ae_limit=with_ae_limit)
    src.pipe = FakePipe(sensor)
    src._colour = sensor
    src.capture = cap
    src.capture_meta = {"requested": cap.summary()}
    src.frame_meta = {}
    src.log = (lambda *a, **k: None) if log is None else log
    return src


# --------------------------------------------------------------------------

def test_units():
    print("\n-- 1. the exposure unit, which is a factor of 100 if guessed --")
    check("a colour sensor advertising 1..10000 is deduced as 100 us units - "
          "166 there is 16.6 ms, which is a plausible indoor shutter, and "
          "166 us is not",
          P.exposure_unit_us(10000) == 100.0)
    check("a depth sensor advertising 1..165000 is deduced as microseconds",
          P.exposure_unit_us(165000) == 1.0)
    check("and the boundary is stated rather than implied: 20000 is the last "
          "range that reads as 100 us units",
          P.exposure_unit_us(20000) == 100.0
          and P.exposure_unit_us(20001) == 1.0)


def test_mains():
    print("\n-- 2. the mains snap --")
    check("9000 us at 60 Hz snaps DOWN to one 8333 us half cycle",
          abs(P.snap_to_mains(9000, 60) - 1e6 / 120.0) < 1e-6,
          f"{P.snap_to_mains(9000, 60):.1f} us")
    check("25000 us at 50 Hz snaps to two 10000 us half cycles",
          abs(P.snap_to_mains(25000, 50) - 20000.0) < 1e-6,
          f"{P.snap_to_mains(25000, 50):.1f} us")
    # DOWN and never up, or an exposure ceiling set for motion blur would be
    # quietly exceeded by the thing that is supposed to respect it.
    check("it never rounds UP, so a blur ceiling still holds",
          all(P.snap_to_mains(us, 60) <= us
              for us in (1000, 5000, 8333, 12000, 40000)))
    check("an exposure SHORTER than one half cycle is left alone rather than "
          "snapped to zero - there is no beat to null down there",
          P.snap_to_mains(3000, 60) == 3000)
    check("no mains frequency means no snap at all",
          P.snap_to_mains(9000, None) == 9000)


def test_env():
    print("\n-- 3. the environment override --")
    os.environ.pop(P.ENV_CAPTURE, None)
    base = P.CaptureConfig(width=848, height=480, fps=30)
    check("with the variable unset the config is untouched",
          P.capture_from_env(P.CaptureConfig(width=848)).width == 848)

    os.environ[P.ENV_CAPTURE] = "width=1280,height=720,lock=1,ae_max_us=8000"
    got = P.capture_from_env(P.CaptureConfig(width=848, height=480, fps=30))
    check("it overrides the constructor's values, which on the direct-attach "
          "path are a default typed into another file",
          (got.width, got.height, got.lock, got.ae_max_us)
          == (1280, 720, True, 8000.0),
          f"{got.width}x{got.height} lock={got.lock} ae_max={got.ae_max_us}")
    check("and leaves everything it did not name alone",
          got.fps == 30 and got.exposure_us is None)

    # A TYPO MUST NOT BE SILENT. A session recorded at the wrong settings with
    # nothing anywhere saying so is this project's most repeated failure.
    os.environ[P.ENV_CAPTURE] = "widht=1280"
    try:
        P.capture_from_env(P.CaptureConfig())
        ok, why = False, "accepted an unknown key"
    except SystemExit as e:
        ok, why = "widht" in str(e) and "Known keys" in str(e), str(e)[:60]
    check("an unknown key is refused, and the message lists the real ones",
          ok, why)

    os.environ[P.ENV_CAPTURE] = "width=wide"
    try:
        P.capture_from_env(P.CaptureConfig())
        ok = False
    except SystemExit:
        ok = True
    check("so is a value that is not a number", ok)

    os.environ[P.ENV_CAPTURE] = "width"
    try:
        P.capture_from_env(P.CaptureConfig())
        ok = False
    except SystemExit:
        ok = True
    check("so is a bare word with no '='", ok)
    os.environ.pop(P.ENV_CAPTURE, None)


def test_depth_resolution_is_separate():
    """Depth and colour do NOT offer the same resolutions, and asking for one
    number on both is refused outright.

    Measured on the real D455 on 2026-09-05, from the device's own table:

        colour   424x240 .. 1280x720, AND 1280x800
        depth    256x144 .. 1280x720             no 1280x800 at all

    So `--camera-capture width=1280,height=800` died with librealsense's
    "Couldn't resolve requests" - which reads as a broken camera rather than
    as an unsupported pairing. 1280x800 is worth having: it is the sensor's
    native frame, 1280x720 is a vertical CROP of it with the same fx, so the
    extra 80 rows are free field of view (63.9 deg VFOV against 58.5).

    The working pair, measured at 30.0/30.0 fps with zero drops and confirmed
    on the robot afterwards, is colour 1280x800 with depth 848x480. Depth is
    aligned to colour and therefore resampled to the colour grid whatever it
    was captured at, so the smaller depth stream costs USB bandwidth and not
    geometry.
    """
    print("\n9. depth and colour resolutions are set separately")
    from pi_camera_node import CaptureConfig, capture_from_string

    d = CaptureConfig()
    check("None means 'the same as colour', so every caller that predates "
          "this keeps its old behaviour exactly",
          d.depth_width is None and d.depth_height is None)

    c = capture_from_string("width=1280,height=800,"
                            "depth_width=848,depth_height=480")
    check("and the pair is expressible through --camera-capture",
          (c.width, c.height, c.depth_width, c.depth_height)
          == (1280, 800, 848, 480),
          f"{c.width}x{c.height} colour, {c.depth_width}x{c.depth_height} depth")

    # The DEFAULT on the direct-attach path must be the measured pair, or the
    # documented capture command fails on a camera that is working perfectly.
    import camera_client as CC
    import inspect
    sig = inspect.signature(CC.LocalCamera.__init__)
    got = {k: sig.parameters[k].default
           for k in ("width", "height", "depth_width", "depth_height")}
    check("LocalCamera defaults to the pair the device actually offers, not "
          "to one number on both",
          got == {"width": 1280, "height": 800,
                  "depth_width": 848, "depth_height": 480}, str(got))
    check("and the depth default is NOT 1280x800, which the device refuses",
          not (got["depth_width"] == 1280 and got["depth_height"] == 800))


def test_default_writes_nothing():
    print("\n-- 4. OFF BY DEFAULT, and off means bit-identical --")
    src = build(P.CaptureConfig())
    src._apply_capture()
    check("an empty capture config writes NO option to the camera at all, so "
          "the driving path keeps doing exactly what it did before",
          src._colour.writes == [], f"wrote {src._colour.writes}")
    check("and auto exposure is still on afterwards",
          src._colour.vals["enable_auto_exposure"] == 1.0)
    a = src.capture_meta["applied"]
    check("but it still RECORDS what the camera is set to, because a session "
          "that cannot say what it ran under cannot be compared with one that "
          "can (CLAUDE.md 17.3)",
          abs(a["exposure_us"] - 16600.0) < 1e-6 and a["gain"] == 64.0,
          f"exposure {a['exposure_us']} us, gain {a['gain']}")


def test_latch():
    print("\n-- 5. the latch, which measures the PICTURE --")
    src = build(P.CaptureConfig(lock=True, settle_s=0.02))
    src._apply_capture()
    v, a = src._colour.vals, src.capture_meta["applied"]
    check("auto is given real FRAMES to converge on, not a sleep - latching "
          "without them freezes whatever the camera powered up with",
          src.pipe.frames > 0, f"{src.pipe.frames} frames drained")
    check("both autos end up OFF",
          v["enable_auto_exposure"] == 0.0
          and v["enable_auto_white_balance"] == 0.0)
    check("it reads auto's own BRIGHTNESS as the target, which is the one "
          "thing about auto the camera can actually report",
          abs(a["auto_luma"] - FakePipe.AUTO_LUMA) < 0.5,
          f"target luma {a['auto_luma']}")
    check("and the locked pair REPRODUCES it, to within a few percent",
          a["match_luma"] is not None
          and abs(a["match_luma"] - FakePipe.AUTO_LUMA)
          <= 0.03 * FakePipe.AUTO_LUMA,
          f"matched {a['match_luma']} vs {FakePipe.AUTO_LUMA}, "
          f"error {a.get('match_error_pct')}%")

    # THE REGRESSION, and it is the whole reason the latch was rewritten.
    # The first version latched what `get_option` reported while auto was on,
    # which on the real camera is the last value anyone WROTE - 166 and 64
    # here - and produced a room 3.6x too dark.
    check("it does NOT freeze the option readback: 166 and 64 are what the "
          "camera claims while auto is running, and they are 3.6x too dark",
          not (v["exposure"] == 166.0 and v["gain"] == 64.0),
          f"exposure {v['exposure']}, gain {v['gain']}")
    check("it prefers the LOWEST gain that can reach the target, because "
          "gain is noise and a longer shutter is what buys it back",
          v["gain"] == 64.0, f"gain {v['gain']} of ladder 0/32/64/96/128")

    src = build(P.CaptureConfig(lock=True, settle_s=0.0, exposure_us=6000))
    src._apply_capture()
    check("an explicit shutter in MICROSECONDS is written in the option's own "
          "units: 6000 us / 100 = 60",
          src._colour.vals["exposure"] == 60.0,
          f"wrote {src._colour.vals['exposure']}")
    check("and the search moves to the GAIN instead, taking the brightest it "
          "has when a fixed short shutter cannot reach the target",
          src._colour.vals["gain"] == 128.0,
          f"gain {src._colour.vals['gain']}")

    src = build(P.CaptureConfig(lock=True, settle_s=0.0, exposure_us=9000,
                                mains_hz=60))
    src._apply_capture()
    check("the mains snap is applied to the shutter that is actually used: "
          "9000 us at 60 Hz becomes 8333 us, written as 83",
          src._colour.vals["exposure"] == 83.0,
          f"wrote {src._colour.vals['exposure']}")

    lines = []
    src = build(P.CaptureConfig(lock=True, settle_s=0.0, ae_max_us=8000),
                log=lines.append)
    src._apply_capture()
    a = src.capture_meta["applied"]
    check("a blur ceiling the room cannot afford is REPORTED rather than "
          "silently producing a dark session",
          a.get("target_unreachable") is True
          and any("UNDEREXPOSED" in l for l in lines),
          f"{[l[:60] for l in lines]}")
    check("and it still uses the brightest pair it is allowed, rather than "
          "giving up on the capture",
          src._colour.vals["gain"] == 128.0
          and src._colour.vals["exposure"] * 100.0 <= 8000.0,
          f"exposure {src._colour.vals['exposure'] * 100:.0f} us, "
          f"gain {src._colour.vals['gain']}")


def test_ceiling():
    print("\n-- 6. the auto exposure ceiling --")
    # The real D455 colour sensor does not have this option at all, so a
    # ceiling can only be held by choosing the shutter ourselves. Both halves
    # are pinned: the device path where it exists, and the fallback where it
    # does not.
    src = build(P.CaptureConfig(ae_max_us=8000), with_ae_limit=True)
    src._apply_capture()
    v = src._colour.vals
    check("where the device HAS the option, the limit is switched on as well "
          "as set - the value alone does nothing on this family",
          v["auto_exposure_limit_toggle"] == 1.0)
    check("and the limit itself is written in the option's units",
          v["auto_exposure_limit"] == 80.0, f"{v['auto_exposure_limit']}")
    check("auto exposure PRIORITY is forced off with it, because a ceiling "
          "means nothing if the camera may stretch the frame period instead",
          v["auto_exposure_priority"] == 0.0)
    check("and auto exposure keeps RUNNING - a ceiling is not a lock, it just "
          "cannot choose a long shutter",
          v["enable_auto_exposure"] == 1.0)

    lines = []
    src = build(P.CaptureConfig(ae_max_us=8000), log=lines.append)
    src._apply_capture()
    v = src._colour.vals
    check("where the device does NOT have it - which is the real D455's "
          "colour sensor - asking for a ceiling locks the shutter instead, "
          "because that is the only way to hold one",
          v["enable_auto_exposure"] == 0.0
          and v["exposure"] * 100.0 <= 8000.0,
          f"exposure {v['exposure'] * 100:.0f} us")
    check("and it says so rather than appearing to have applied a ceiling "
          "that is not in force",
          any("no auto exposure limit" in l for l in lines),
          f"{[l[:60] for l in lines]}")


def test_banner():
    print("\n-- 7. the banner says which contract it is running --")
    src = build(P.CaptureConfig())
    src._apply_capture()
    txt = " ".join(src.banner())
    check("an unlocked camera reads AUTO", "AUTO" in txt and "LOCKED" not in txt,
          txt[:90])
    src = build(P.CaptureConfig(lock=True, settle_s=0.0))
    src._apply_capture()
    txt = " ".join(src.banner())
    check("a locked one says so, and says out loud that it is the wrong "
          "setting for driving between rooms of different brightness",
          "LOCKED" in txt and "FROZEN" in txt, txt[:90])


def test_sharpness():
    print("\n-- 8. the blur number --")
    rng = np.random.default_rng(7)
    img = (rng.random((240, 320, 3)) * 255).astype(np.uint8)
    sharp = P.sharpness_var_laplacian(img)
    if sharp is None:
        print("  [SKIP] opencv is not installed for this interpreter, so the "
              "sharpness metric was NOT exercised")
        return
    try:
        import cv2
    except ImportError:                              # pragma: no cover
        return
    blurred = cv2.GaussianBlur(img, (9, 9), 3.0)
    vb = P.sharpness_var_laplacian(blurred)
    check("blurring an image lowers the variance of the Laplacian, which is "
          "the whole property an offline pass leans on",
          vb < sharp * 0.5, f"sharp {sharp:.0f} -> blurred {vb:.0f}")

    # A HORIZONTAL smear is what a rolling shutter on a TURNING tank makes,
    # and a metric that only saw isotropic blur would miss it.
    smear = cv2.blur(img, (11, 1))
    vs = P.sharpness_var_laplacian(smear)
    check("and a purely HORIZONTAL smear, which is what a turning tank makes, "
          "lowers it too", vs < sharp * 0.5, f"{vs:.0f}")

    # The comparison it does NOT support, stated as a test so nobody writes a
    # fixed threshold: a sharp picture of something plain scores lower than a
    # blurred picture of something busy.
    plain = np.full((240, 320, 3), 128, np.uint8)
    plain[100:140, :] = 130
    check("a SHARP frame of a plain wall scores below a BLURRED frame of a "
          "busy one, so there is no absolute threshold to write down - only "
          "a comparison within one scene",
          P.sharpness_var_laplacian(plain) < vb,
          f"plain {P.sharpness_var_laplacian(plain):.1f} vs blurred {vb:.0f}")


def main():
    print("=" * 74)
    print("D455 CAPTURE SETTINGS - units, latch, ceiling, environment, blur")
    print("=" * 74)
    test_units()
    test_mains()
    test_env()
    test_depth_resolution_is_separate()
    test_default_writes_nothing()
    test_latch()
    test_ceiling()
    test_banner()
    test_sharpness()
    print("\n" + "=" * 74)
    bad = results.count(False)
    print(f"{len(results)} checks, {bad} failed" if bad
          else f"all {len(results)} checks passed")
    print("=" * 74)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
