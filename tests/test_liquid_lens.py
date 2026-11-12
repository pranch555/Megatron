"""liquid_lens.py and its hooks in lens_view.py: the weld camera's autofocus.

    cd /mnt/ssd/Megatron-weld
    /mnt/ssd/tank_venv/bin/python tests/test_liquid_lens.py

WHY THIS FILE EXISTS. The Edmund 16 mm f/5 lens focuses with a Corning
Varioptic liquid lens, driven by a Maxim MAX14574 on I2C, and autofocus is
a sweep of that driver against an image score. On 2026-10-14, the day this
was written, the driver board was NOT wired to the Jetson, so nothing here
has touched the real lens (WELD_INSPECTION.md 8.31). What can be pinned
without it is pinned:

    1  the score subtracts the sensor's own noise: far out of focus the raw
       score climbs with noise alone and the detail term does not
    2  the MAX14574 against a FAKE CHIP: the 10-bit code split across the
       right registers, a dropped write retried, and a code that never reads
       back NEVER applied
    3  the sweep finds a peak it was not told about, says EDGE at the end of
       the range, NOT FOUND on a blank scene, and stops when told
    4  end to end: LensControl with a fake chip and frames whose blur follows
       the chip's APPLIED code lands on the hidden best, holds exposure for
       the sweep and gives it back
    5  lens_view.Viewer.fresh_crops waits for frames published AFTER the call
       and throws the first away
    6  lens_view's /lens and /autofocus refuse without a driver and work
       with one
    7  THE FAST SWEEP (2026-10-15, WELD_INSPECTION.md 8.33) on a VIRTUAL lens
       that follows the chip's applied code through a first-order lag, in
       virtual time: it lands within 4 codes for lags of 0 to 30 ms, MEASURES
       the lag, finds the ends of the range, says nothing-to-focus-on on a
       blank scene, stops when told, and leaves the lens on its answer
    8  LensControl with a fast feed: the window is always given back, a
       refused window falls back to the slow sweep, a stalled camera puts
       the lens back, and a chip that RESETS WHEN WOKEN (measured on the
       robot 2026-10-15) is refused with the reason, not swept
    9  lens_view's pieces that need no camera: where the window goes on an
       upside-down sensor, the starve-stop-destroy order that keeps Aravis
       0.8.20 from hanging and the Tegra USB controller alive, set_auto's
       order, and a publisher that never holds up the camera loop

NO REAL LENS, NO REAL CHIP. The register map is the public MAX14574
library's; if the real chip disagrees, group 2 cannot know. The camera
timings in 8.33 were measured on the robot; nothing here talks to it.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np                                            # noqa: E402
import cv2                                                    # noqa: E402

import liquid_lens as LL                                      # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f"   ({detail})" if detail else ""))


def texture(n=640, seed=1):
    """A scene with edges at several scales: blocks, lines and fine grain."""
    rng = np.random.default_rng(seed)
    img = np.kron(rng.integers(40, 220, (n // 32, n // 32)), np.ones((32, 32)))
    img += np.kron(rng.integers(-30, 30, (n // 4, n // 4)), np.ones((4, 4)))
    img[::40, :] = 250
    return np.clip(img, 0, 255).astype(np.float32)


class FakeMax:
    """A MAX14574 at 0x77: registers, the UPDATE that applies the latched
    code, the fault check, and three ways to misbehave."""

    def __init__(self, drop_llv=0, corrupt=False, open_fault=False, wake_resets=False):
        self.reg = {r: 0 for r in range(0x0B)}
        # The robot's board, measured 2026-10-15: setting USERMODE's SM (wake)
        # bit resets every register to zero, so it never stays awake.
        self.wake_resets = wake_resets
        self.reads = 0                   # register reads, to see what is read back
        self.applied = None          # the code on the lens, set only by UPDATE
        self.drop_llv = drop_llv     # this many writes to LLV1 are lost
        self.corrupt = corrupt       # the LLV registers always read back wrong
        self.open_fault = open_fault
        self.updates = 0
        self.bus_no = "fake"

    def write_byte_data(self, addr, reg, val):
        if addr != LL.LENS_ADDR:
            raise OSError(121, "Remote I/O error")
        if reg == LL.R_LLV[0] and self.drop_llv > 0:
            self.drop_llv -= 1
            return
        if reg == LL.R_USERMODE and val & LL.USERMODE_SM and self.wake_resets:
            self.reg = {r: 0 for r in range(0x0B)}
            self.applied = None
            return
        if reg == LL.R_CMND:
            if val & LL.CMND_UPD_OUT:
                lsb = self.reg[LL.R_LSB]
                self.applied = ((self.reg[LL.R_LLV[0]] << 2) | (lsb & 3)) & 0x3FF
                self.updates += 1
            if val & LL.CMND_CHK_FAIL:
                self.reg[LL.R_FAIL] = 0x40 if self.open_fault else 0
            self.reg[LL.R_CMND] = 0          # the check finishes at once
            return
        self.reg[reg] = val & 0xFF

    def read_byte_data(self, addr, reg):
        if addr != LL.LENS_ADDR:
            raise OSError(121, "Remote I/O error")
        self.reads += 1
        if reg == LL.R_TSENSE:
            return 127 + 60                  # (60 x 1.6) - 60 = 36 C
        v = self.reg.get(reg, 0)
        if self.corrupt and reg in LL.R_LLV:
            v ^= 0x01
        return v


class FakeFrames:
    """The focus box as the camera would see it: `texture()` blurred by how
    far the chip's APPLIED code is from `best`, fresh noise every frame. It
    reads the chip, not the tool, so a code written but never UPDATEd does
    not focus. Counts the frames it hands out and whether exposure is held."""

    def __init__(self, chip, best=640, blur_per_code=0.05, noise=6.0, blank=False):
        self.chip, self.best, self.k, self.noise = chip, best, blur_per_code, noise
        self.scene = np.full((640, 640), 120.0, np.float32) if blank else texture(640)
        self.rng = np.random.default_rng(7)
        self.handed = 0
        self.held = False
        self.held_during = []

    def grab(self, n, skip=1, timeout=3.0):
        code = self.chip.applied if self.chip.applied is not None else 0
        img = cv2.GaussianBlur(self.scene, (0, 0), 0.4 + self.k * abs(code - self.best))
        self.handed += n + skip
        self.held_during.append(self.held)
        return [np.clip(img + self.rng.normal(0, self.noise, img.shape), 0, 255).astype(np.uint8)
                for _ in range(n)]

    def hold(self):
        self.held = True

        def restore():
            self.held = False
        return restore


class VirtualFeed:
    """A camera in VIRTUAL time, as liquid_lens.fast_autofocus reads one,
    looking through a lens that follows the chip's APPLIED code with a
    first-order lag `tau`. Frames come every `period`; each is scored at the
    lens position at the middle of its exposure. Lens writes are noticed
    whenever the sweep asks the time, which it does right after each one.
    No real time passes, so a sweep of 100 frames runs in well under a second
    and its own clock says how long the robot would take."""

    def __init__(self, chip, best=640, tau=0.02, period=0.0069, exposure=0.004, noise=4.0,
                 k=0.03, blank=False, stall_after=None, seed=5):
        self.chip, self.best, self.tau, self.k, self.noise = chip, best, tau, k, noise
        self.period_s, self.exposure_s = period, exposure
        self.pop_to_start_s = exposure + period
        self.pop_to_mid_s = exposure / 2 + period
        self.t = 0.0
        self.hist = [(0.0, float(chip.applied or 0))]
        self.next_pop = period
        self.frames = []
        n = 192
        rng = np.random.default_rng(1)
        img = np.kron(rng.integers(40, 220, (n // 16, n // 16)), np.ones((16, 16)))
        img += np.kron(rng.integers(-30, 30, (n // 4, n // 4)), np.ones((4, 4)))
        img[::20, :] = 250
        self.scene = (np.full((n, n), 120.0) if blank else np.clip(img, 0, 255)).astype(np.float32)
        self.rng = np.random.default_rng(seed)
        self.stall_after = stall_after

    def _observe(self):
        a = float(self.chip.applied or 0)
        if a != self.hist[-1][1]:
            self.hist.append((self.t, a))

    def _pos(self, t):
        pos = self.hist[0][1]
        for i, (ti, ci) in enumerate(self.hist):
            if ti > t:
                break
            t_end = min(self.hist[i + 1][0], t) if i + 1 < len(self.hist) else t
            pos = ci + (pos - ci) * (math.exp(-(t_end - ti) / self.tau) if self.tau > 0 else 0.0)
        return pos

    def _advance(self, t_new):
        while self.next_pop <= t_new:
            if self.stall_after is not None and len(self.frames) >= self.stall_after:
                self.next_pop = float("inf")
                break
            pos = self._pos(self.next_pop - self.pop_to_mid_s)
            img = cv2.GaussianBlur(self.scene, (0, 0), 0.4 + self.k * abs(pos - self.best))
            g = img + self.rng.normal(0, self.noise, img.shape).astype(np.float32)
            self.frames.append((self.next_pop, LL.total_score(g), g))
            self.next_pop += self.period_s
        self.t = max(self.t, t_new)

    def now(self):
        self._observe()
        return self.t

    def sleep(self, dt):
        self._observe()
        self._advance(self.t + max(dt, 0.0))

    def samples(self, since):
        return [(t, s) for t, s, _g in self.frames if t > since]

    def wait(self, since, n, timeout):
        self._observe()
        t_lim = self.t + timeout
        while True:
            got = [(t, s) for t, s, _g in self.frames if t > since]
            if len(got) >= n:
                self._advance(got[n - 1][0])
                return got[:n]
            if self.next_pop > t_lim:
                self._advance(t_lim)
                return None
            self._advance(self.next_pop)

    def pair(self, since, timeout):
        if self.wait(since, 2, timeout) is None:
            return None
        g = [x for x in self.frames if x[0] > since][:2]
        return g[0][2], g[1][2]


def virtual_af(best, tau, seed=5, chip=None, **kw):
    """One fast sweep against a VirtualFeed, the way LensControl runs it."""
    chip = chip or FakeMax()
    moves = []

    def move(c, verify=True):
        moves.append((int(c), bool(verify)))
        chip.applied = min(max(int(c), 0), LL.CODE_MAX)
    feed = VirtualFeed(chip, best=best, tau=tau, seed=seed, **kw)
    a, b = feed.pair(feed.now(), 1.0)
    _t, noise = LL.focus_terms(a, b)
    res = LL.fast_autofocus(move, feed, noise, pre_s=0.0)
    return res, chip, moves


def bare_viewer():
    """A lens_view.Viewer with no camera and every attribute __init__ sets,
    for the pieces that can be tested without one."""
    import lens_view as LV
    v = LV.Viewer.__new__(LV.Viewer)
    v.focus_frac, v.lock, v.peak, v.auto = (0.5, 0.5), threading.Lock(), 0.0, True
    v.frames = v.incomplete = v.restarts = 0
    v.frame_cv, v.pub_seq, v.focus_grey = threading.Condition(), 0, None
    v.full_jpg = v.crop_jpg = b""
    v.stats = {}
    v.cam_lock = threading.RLock()
    v._eg, v._eg_t = (float("nan"), float("nan")), 0.0
    v._latest_cv = threading.Condition()
    v._latest, v._latest_seq = None, 0
    v._pause_req, v._paused = threading.Event(), threading.Event()
    v.full = (0, 0, 2448, 2048)
    v.running = True
    return v


def main():
    LL.SETTLE_S = 0.0               # the fakes have nothing to settle
    LL.WAKE_S = 0.0                 # ... or to wake

    # -- 1. the score ---------------------------------------------------------
    print("\n1. the score subtracts the sensor's own noise")
    rng = np.random.default_rng(3)
    far = cv2.GaussianBlur(texture(), (0, 0), 12.0)
    totals, details = [], []
    for sd in (2.0, 4.0, 8.0):
        tt, dd = [], []
        for _ in range(4):
            t, n = LL.focus_terms(far + rng.normal(0, sd, far.shape),
                                  far + rng.normal(0, sd, far.shape))
            tt.append(t)
            dd.append(t - n)
        totals.append(np.mean(tt))
        details.append(np.mean(dd))
    spread = (max(details) - min(details)) / np.mean(details)
    check("far out of focus, the RAW score climbs with noise alone (the 2026-10-14 failure)",
          totals[-1] > 2.0 * totals[0], f"{totals[0]:.5f} -> {totals[-1]:.5f}")
    check("far out of focus, the detail term stays within 25% from noise sd 2 to 8",
          spread < 0.25, f"spread {spread:.1%}")
    blurs = []
    for s in (0.5, 1.5, 3.0, 6.0):
        img = cv2.GaussianBlur(texture(), (0, 0), s)
        t, n = LL.focus_terms(img + rng.normal(0, 6, img.shape), img + rng.normal(0, 6, img.shape))
        blurs.append(t - n)
    check("the detail term falls as the blur grows",
          all(x > y for x, y in zip(blurs, blurs[1:])), f"{[round(x, 5) for x in blurs]}")
    base = cv2.GaussianBlur(texture(), (0, 0), 2.0)
    check("the score does not depend on brightness (exposure and gain)",
          abs(LL.total_score(base) - LL.total_score(base * 2.0)) / LL.total_score(base) < 1e-3)

    # -- 2. the MAX14574 --------------------------------------------------------
    print("\n2. the MAX14574 register writes, against a fake chip")
    chip = FakeMax()
    lens = LL.LiquidLens(chip)
    ok = lens.start(613)
    check("start switches the output ACTIVE and applies the first code",
          ok and chip.reg[LL.R_USERMODE] & LL.USERMODE_ACTIVE and chip.applied == 613)
    check("613 = 0b1001100101: high eight bits 153 in all four LLV registers, "
          "low two bits 1 in every slot of register 4",
          all(chip.reg[r] == 153 for r in LL.R_LLV) and chip.reg[LL.R_LSB] == 0b01010101,
          f"LLV {[chip.reg[r] for r in LL.R_LLV]}, LSB {chip.reg[LL.R_LSB]:#010b}")
    check("code 1023 is 69.92 V and code 0 is 24.4 V",
          LL.code_volts(1023) == 69.92 and LL.code_volts(0) == 24.4)
    chip = FakeMax(drop_llv=1)
    lens = LL.LiquidLens(chip)
    ok = lens.set_code(300)
    check("a DROPPED write is caught by the read-back and retried",
          ok and chip.applied == 300 and lens.write_retries == 1,
          f"applied {chip.applied}, retries {lens.write_retries}")
    chip = FakeMax(corrupt=True)
    chip.applied = 100
    lens = LL.LiquidLens(chip)
    ok = lens.set_code(400)
    check("a code that never reads back is NEVER applied, and is reported",
          not ok and chip.applied == 100 and chip.updates == 0 and lens.write_failures == 1,
          f"applied {chip.applied}, updates {chip.updates}")
    c1, c2 = FakeMax(), FakeMax()
    LL.LiquidLens(c1).set_code(5000)
    LL.LiquidLens(c2).set_code(-3)
    check("codes are clamped to 0..1023", c1.applied == 1023 and c2.applied == 0)
    try:
        LL.LiquidLens(FakeMax(), addr=0x50)
        missing = False
    except LL.LensMissing:
        missing = True
    check("nothing at the address raises LensMissing, not a crash", missing)
    check("the driver's open-circuit fault is reported in words",
          any("open circuit" in f for f in LL.LiquidLens(FakeMax(open_fault=True)).faults()))
    check("its temperature register reads as degrees",
          LL.LiquidLens(FakeMax()).temperature_c() == 36.0)
    lens = LL.LiquidLens(chip := FakeMax())
    lens.start()
    lens.stop()
    check("stop switches the output off (the lens relaxes)",
          not chip.reg[LL.R_USERMODE] & LL.USERMODE_ACTIVE)
    check("stop puts the chip to SLEEP (USERMODE 0): SM alone would WAKE it",
          chip.reg[LL.R_USERMODE] == 0, f"USERMODE {chip.reg[LL.R_USERMODE]:#04x}")
    sleepy = FakeMax(wake_resets=True)
    try:
        LL.LiquidLens(sleepy).start(512)
        raised = None
    except LL.LensWontWake as e:
        raised = str(e)
    check("a chip that RESETS when woken (the robot's, 2026-10-15) is refused at start, "
          "and the reason names its supply", raised is not None and "SUPPLY" in raised
          and sleepy.applied is None, raised)
    lens = LL.LiquidLens(chip := FakeMax())
    lens.start(300)
    awake_then = lens.awake()
    chip.reg = {r: 0 for r in range(0x0B)}
    check("awake() is true after a good start and false once the chip has reset",
          awake_then and not lens.awake())
    chip = FakeMax()
    lens = LL.LiquidLens(chip)
    r0 = chip.reads
    ok = lens.set_code(700, verify=False)
    check("set_code(verify=False), the moving sweep's write, applies with NO read-back",
          ok and chip.applied == 700 and chip.reads == r0, f"{chip.reads - r0} reads")

    # -- 3. the sweep ------------------------------------------------------------
    print("\n3. the sweep, on a score it can only find by looking")

    def peak_at(best, width=25.0):
        state = {"c": None}

        def move(c):
            state["c"] = c

        def score():
            d = 1.0 / (1.0 + ((state["c"] - best) / width) ** 2)
            return d, d / 0.1
        return move, score
    for hidden in (37, 512, 703, 990):
        move, score = peak_at(hidden)
        res = LL.autofocus(move, score)
        check(f"a peak at {hidden} is found within one fine step",
              res["found"] and abs(res["best"] - hidden) <= LL.AF_FINE and not res["edge"],
              f"best {res['best']}, {res['points']} points")
    move, score = peak_at(1100)
    res = LL.autofocus(move, score)
    check("a peak BEYOND the range ends at the edge and says EDGE",
          res["best"] == LL.CODE_MAX and res["edge"], f"best {res['best']}")
    res = LL.autofocus(lambda c: None, lambda: (0.001, 0.04))
    check("a blank scene says NOT FOUND rather than picking a noise peak", not res["found"])
    stop = threading.Event()
    n = {"k": 0}

    def counting_move(c):
        n["k"] += 1
        if n["k"] == 5:
            stop.set()
    res = LL.autofocus(counting_move, lambda: (1.0, 10.0), stop=stop)
    check("a stop ends the sweep and the lens is not moved again",
          res["aborted"] and n["k"] == 5, f"{n['k']} moves")

    # -- 4. end to end -------------------------------------------------------------
    print("\n4. end to end: LensControl, a fake chip, frames that follow it")
    chip = FakeMax()
    fr = FakeFrames(chip, best=640)
    logs = []
    lc = LL.LensControl(finder=lambda: LL.LiquidLens(chip), grab=fr.grab, hold=fr.hold,
                        log=logs.append)
    lc.poll()
    check("the watch finds the driver and starts it at mid-range",
          lc.info.get("present") and chip.applied == LL.START_CODE)
    t0 = time.time()
    af = lc.run_autofocus()
    check("autofocus lands within 8 codes of the hidden best (640)",
          af["state"] == "done" and abs(chip.applied - 640) <= 8,
          f"lens at {chip.applied}, {af.get('points')} points, {time.time() - t0:.1f} s")
    check("exposure was HELD for every frame of the sweep, and given back after",
          all(fr.held_during) and not fr.held, f"{len(fr.held_during)} grabs")
    check("two frames a point (one thrown away, one scored), plus one pair for the noise",
          fr.handed == 2 * af["points"] + 3, f"{fr.handed} frames, {af['points']} points")
    blank = FakeMax()
    lc2 = LL.LensControl(finder=lambda: LL.LiquidLens(blank),
                         grab=FakeFrames(blank, blank=True).grab, log=logs.append)
    lc2.poll()
    af2 = lc2.run_autofocus()
    check("on a blank scene it FAILS and says why",
          af2["state"] == "failed" and "nothing to focus on" in af2["msg"], af2.get("msg"))
    stall_chip = FakeMax()
    stall_fr = FakeFrames(stall_chip, best=640)
    n_grabs = {"k": 0}

    def stalling_grab(n, skip=1, timeout=3.0):
        n_grabs["k"] += 1
        return stall_fr.grab(n, skip, timeout) if n_grabs["k"] <= 3 else None
    lc_s = LL.LensControl(finder=lambda: LL.LiquidLens(stall_chip), grab=stalling_grab,
                          log=logs.append)
    lc_s.poll()
    lc_s.set(code=300)
    af_s = lc_s.run_autofocus()
    check("frames that STOP mid-sweep end it at once (8.32), and the lens goes back "
          "to where it started",
          af_s["state"] == "failed" and "stopped delivering frames" in af_s["msg"]
          and stall_chip.applied == 300 and n_grabs["k"] == 4,
          f"{af_s['msg']}; lens at {stall_chip.applied}, {n_grabs['k']} grabs")
    lc3 = LL.LensControl(finder=lambda: None, grab=fr.grab, log=logs.append)
    lc3.poll()
    ok, msg = lc3.start_autofocus()
    check("autofocus with no driver is refused, not attempted", not ok and "not connected" in msg)
    gone = {"chip": FakeMax()}

    class Unplugged(FakeMax):
        def read_byte_data(self, addr, reg):
            raise OSError(121, "Remote I/O error")
    lc4 = LL.LensControl(finder=lambda: LL.LiquidLens(gone["chip"]), grab=fr.grab, log=logs.append)
    lc4.poll()
    lc4.lens.bus = Unplugged()
    lc4.poll()
    check("a driver that stops answering is dropped and reported, not a crash",
          lc4.lens is None and not lc4.info["present"] and "lost" in lc4.info.get("error", ""))

    # -- 5. lens_view: fresh frames ---------------------------------------------------
    print("\n5. lens_view.Viewer.fresh_crops waits for NEW frames")
    import lens_view as LV

    class NoCam:
        def get_exposure_time(self):
            raise RuntimeError("no camera")
    v = bare_viewer()
    v.cam = NoCam()
    v._publish(np.full((480, 640, 3), 7, np.uint8))     # a frame from BEFORE the call

    def feeder():
        for k in range(1, 5):
            time.sleep(0.05)
            v._publish(np.full((480, 640, 3), 10 * k, np.uint8))
    threading.Thread(target=feeder, daemon=True).start()
    got = v.fresh_crops(2, skip=1, timeout=3.0)
    vals = [int(g.mean()) for g in got] if got else None
    check("it skips the first new frame and returns the next two, never an old one",
          vals == [20, 30], f"{vals} (frames published 10, 20, 30, 40 after an old 7)")
    check("the crop is the focus box, CENTRE_FRAC of the short side",
          got is not None and got[0].shape == (int(480 * LV.CENTRE_FRAC),) * 2,
          f"{got[0].shape if got else None}")
    check("with no frames it gives up and says None", v.fresh_crops(1, timeout=0.2) is None)

    # -- 6. lens_view's endpoints -------------------------------------------------------
    print("\n6. lens_view's /lens and /autofocus")
    from http.server import ThreadingHTTPServer
    v.stats = {"sharp": 1.0}
    chip = FakeMax()
    lc5 = LL.LensControl(finder=lambda: None, grab=FakeFrames(chip).grab, log=logs.append)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), LV.make_handler(v, None, lc5))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def post(path, body):
        req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def stats():
        with urllib.request.urlopen(base + "/stats.json", timeout=5) as r:
            return json.loads(r.read())
    st, _ = post("/lens", {"code": 300})
    check("a focus command with no driver is refused (409)", st == 409, st)
    st, _ = post("/autofocus", {})
    check("autofocus with no driver is refused (409)", st == 409, st)
    st, _ = post("/lens", {})
    check("a focus command with no code or step is refused (400)", st == 400, st)
    s = stats()
    check("/stats.json says the driver is absent", s["lens"]["present"] is False, s["lens"])
    lc5.finder = lambda: LL.LiquidLens(chip)
    lc5.poll()
    st, _ = post("/lens", {"code": 300})
    check("with the driver, a focus code reaches the chip", st == 200 and chip.applied == 300,
          chip.applied)
    st, _ = post("/lens", {"step": -16})
    check("a step moves relative to where it is", st == 200 and chip.applied == 284, chip.applied)
    st, _ = post("/autofocus", {})
    lc5._af_thread.join(timeout=30)
    s = stats()
    check("autofocus from the page runs and reports", st == 200 and s["af"]["state"] == "done"
          and abs(chip.applied - 640) <= 8, f"{s['af'].get('msg')}, chip {chip.applied}")
    httpd.shutdown()
    httpd.server_close()
    httpd2 = ThreadingHTTPServer(("127.0.0.1", 0), LV.make_handler(v, None, None))
    threading.Thread(target=httpd2.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd2.server_address[1]}"
    st, _ = post("/autofocus", {})
    check("started with --lens none, autofocus is refused and stats say lens null",
          st == 409 and stats()["lens"] is None, st)
    httpd2.shutdown()
    httpd2.server_close()

    # -- 7. the fast sweep ----------------------------------------------------------------
    print("\n7. the fast sweep, on a virtual lens that lags behind its codes")
    rng = np.random.default_rng(100)
    for tau in (0.0, 0.01, 0.03):
        errs = []
        for i in range(8):
            best = int(rng.integers(10, 1014))
            res, chip, _m = virtual_af(best, tau, seed=100 + i)
            errs.append(abs(res["best"] - best) if res["best"] is not None else 9999)
        check(f"lens lag {tau * 1e3:.0f} ms: 8 hidden targets, every one landed within 4 codes",
              max(errs) <= 4, f"errors {errs}")
    res, chip, moves = virtual_af(500, 0.02)
    check("it MEASURES the lens's lag: 20 ms in, within 2 ms out",
          abs(res["lag_ms"] - 20.0) <= 2.0, f"{res['lag_ms']} ms")
    check("the lens is left ON the code it reports", chip.applied == res["best"],
          f"lens {chip.applied}, reported {res['best']}")
    n_moving = sum(1 for _c, v in moves if not v)
    check("the moving passes write without read-back (33 codes up, a SHORT way down round "
          "the peak, and the start), every code it settles on is read back",
          33 + 3 <= n_moving <= 33 + 1 + 11 and moves[-1][1]
          and all(v for _c, v in moves[n_moving:]),
          f"{n_moving} unverified writes of {len(moves)}")
    res, chip, _m = virtual_af(640, 0.01)
    check("at the robot's measured 145 fps (6.9 ms frames) with a 10 ms lens, the sweep takes "
          "under 0.8 s of camera time (the slow sweep: 13.8 s on the robot)",
          res["seconds"] < 0.8 and abs(res["best"] - 640) <= 4, f"{res['seconds']} s, best {res['best']}")
    res, chip, _m = virtual_af(1100, 0.01)
    check("a target beyond the top of the range ends at 1023 and says EDGE",
          res["best"] == LL.CODE_MAX and res["edge"], f"best {res['best']}")
    res, chip, _m = virtual_af(-60, 0.01)
    check("... and one below the bottom ends at 0, EDGE", res["best"] == 0 and res["edge"],
          f"best {res['best']}")
    res, chip, _m = virtual_af(500, 0.01, blank=True)
    check("a blank scene stops after the moving passes: nothing to focus on, not aborted, "
          "no settled points", res["best"] is None and res["found"] is False
          and res["aborted"] is False and res["points"] == 0,
          f"moving peak {res.get('moving_peak_x_noise')} x noise")
    stop = threading.Event()
    chip = FakeMax()
    n = {"k": 0}

    def stopping_move(c, verify=True):
        n["k"] += 1
        chip.applied = c
        if n["k"] == 10:
            stop.set()
    feed = VirtualFeed(chip, best=500, tau=0.01)
    a, b = feed.pair(feed.now(), 1.0)
    res = LL.fast_autofocus(stopping_move, feed, LL.focus_terms(a, b)[1], stop=stop, pre_s=0.0)
    check("a stop ends it at once: aborted, and the lens is not moved again",
          res["aborted"] and n["k"] == 10, f"{n['k']} moves")
    near = []
    for best, around in ((640, 600), (300, 380), (990, 960), (40, 10)):
        r_full, _c, m_full = virtual_af(best, 0.01, seed=11)
        chip = FakeMax()
        chip.applied = around

        def mv(c, verify=True, chip=chip, log=[]):
            log.append(c)
            chip.applied = min(max(int(c), 0), LL.CODE_MAX)
        feed = VirtualFeed(chip, best=best, tau=0.01, seed=11)
        a, b = feed.pair(feed.now(), 1.0)
        r = LL.fast_autofocus(mv, feed, LL.focus_terms(a, b)[1], pre_s=0.0, around=around)
        near.append((best, around, r["best"], r["local"], r["frames"], r_full["frames"],
                     r["seconds"], r_full["seconds"]))
    check("a REFOCUS from near the old focus stays local, lands within 4 codes, and takes "
          "fewer frames and less time than the whole range",
          all(loc and abs(got - best) <= 4 and fr < ff and t < tf
              for best, _a, got, loc, fr, ff, t, tf in near),
          "; ".join(f"{b}<-{a}: {g} local={l} {fr} vs {ff} frames, {t:.2f} vs {tf:.2f} s"
                    for b, a, g, l, fr, ff, t, tf in near))
    chip = FakeMax()
    chip.applied = 200

    def mv2(c, verify=True):
        chip.applied = min(max(int(c), 0), LL.CODE_MAX)
    feed = VirtualFeed(chip, best=800, tau=0.01, seed=12)
    a, b = feed.pair(feed.now(), 1.0)
    r = LL.fast_autofocus(mv2, feed, LL.focus_terms(a, b)[1], pre_s=0.0, around=200)
    check("a refocus whose target has MOVED out of the local window falls back to the whole "
          "range, says so, and still lands", r["local_missed"] and not r["local"]
          and abs(r["best"] - 800) <= 4, f"best {r['best']}, local_missed {r['local_missed']}")
    try:
        virtual_af(500, 0.01, stall_after=45)
        stalled = False
    except LL.NoFrames:
        stalled = True
    check("frames that stop mid-sweep raise NoFrames rather than scoring nothing", stalled)

    # -- 8. LensControl with a fast feed ---------------------------------------------------
    print("\n8. LensControl with a fast feed")

    def make_ctx(chip, tally, **kw):
        @contextlib.contextmanager
        def ctx():
            tally["enter"] += 1
            feed = VirtualFeed(chip, **kw)       # made here: the lens is already at lo
            try:
                yield feed
            finally:
                tally["exit"] += 1
        return ctx
    chip = FakeMax()
    tally = {"enter": 0, "exit": 0}
    fr = FakeFrames(chip, best=640)
    lc = LL.LensControl(finder=lambda: LL.LiquidLens(chip), grab=fr.grab, hold=fr.hold,
                        log=logs.append, fast=make_ctx(chip, tally, best=700, tau=0.01))
    lc.poll()
    af = lc.run_autofocus()
    check("autofocus uses the fast sweep and lands within 4 codes of the hidden best (700)",
          af["state"] == "done" and af.get("mode") == "fast" and abs(chip.applied - 700) <= 4,
          f"{af.get('msg')}, lens {chip.applied}")
    check("the window was opened once and given back once, and the slow path's frames "
          "were never asked for", tally == {"enter": 1, "exit": 1} and fr.handed == 0,
          f"{tally}, {fr.handed} slow frames")
    first = af
    af = lc.run_autofocus()
    check("the NEXT press is a refocus round the lens's code, and lands just as well",
          not first.get("local") and af.get("local") and abs(chip.applied - 700) <= 4
          and af["frames"] < first["frames"],
          f"{af.get('frames')} frames against {first.get('frames')}, lens {chip.applied}")
    af = lc.run_autofocus(full=True)
    check("Full sweep (full=True) covers the whole range even after a good focus",
          af["state"] == "done" and not af.get("local") and not af.get("local_missed")
          and abs(chip.applied - 700) <= 4, f"local {af.get('local')}, lens {chip.applied}")
    chip = FakeMax()
    tally = {"enter": 0, "exit": 0}
    lc_s = LL.LensControl(finder=lambda: LL.LiquidLens(chip), grab=FakeFrames(chip).grab,
                          log=logs.append,
                          fast=make_ctx(chip, tally, best=700, tau=0.01, stall_after=45))
    lc_s.poll()
    lc_s.set(code=300)
    af = lc_s.run_autofocus()
    check("a camera that stalls mid-sweep: it fails and says so, the lens goes back to 300, "
          "and the window is still given back", af["state"] == "failed"
          and chip.applied == 300 and tally["exit"] == 1, f"{af.get('msg')}; lens {chip.applied}")

    @contextlib.contextmanager
    def refusing():
        raise RuntimeError("the preview stream did not stop")
        yield  # pragma: no cover
    chip = FakeMax()
    fr = FakeFrames(chip, best=640)
    lc_r = LL.LensControl(finder=lambda: LL.LiquidLens(chip), grab=fr.grab, hold=fr.hold,
                          log=logs.append, fast=refusing)
    lc_r.poll()
    af = lc_r.run_autofocus()
    check("a camera that refuses the window falls back to the slow sweep, and still lands",
          af["state"] == "done" and af.get("mode") == "slow" and abs(chip.applied - 640) <= 8,
          f"{af.get('mode')}, lens {chip.applied}")
    calls = {"n": 0}
    logs_w = []

    def resetting_finder():
        calls["n"] += 1
        return LL.LiquidLens(FakeMax(wake_resets=True))
    lc_w = LL.LensControl(finder=resetting_finder, grab=FakeFrames(FakeMax()).grab,
                          log=logs_w.append)
    lc_w.poll()
    check("a chip that resets when woken is shown PRESENT but NOT AWAKE, with the reason",
          lc_w.info.get("present") and lc_w.info.get("awake") is False
          and "SUPPLY" in lc_w.info.get("error", ""), lc_w.info.get("error"))
    ok, msg = lc_w.start_autofocus()
    check("autofocus is refused with that reason instead of sweeping a lens that cannot move",
          not ok and "SUPPLY" in msg, msg)
    lc_w.poll()
    lc_w.poll()
    check("it is not woken again for WAKE_RETRY_S (every try resets the board), and the "
          "reason is logged once", calls["n"] == 1 and sum("SUPPLY" in m for m in logs_w) == 1,
          f"{calls['n']} wakes, {len(logs_w)} log lines")
    chip = FakeMax()
    lc_b = LL.LensControl(finder=lambda: LL.LiquidLens(chip), grab=FakeFrames(chip).grab,
                          log=logs.append)
    lc_b.poll()
    chip.reg = {r: 0 for r in range(0x0B)}       # it reset after a good start
    lc_b.poll()
    check("a chip that resets AFTER a good start is dropped and reported at the next look",
          lc_b.lens is None and lc_b.info.get("awake") is False)

    # -- 9. lens_view, no camera ---------------------------------------------------------
    print("\n9. lens_view's pieces that need no camera")
    W, H = 2448, 2048
    x, y, w, h = LV.af_region((0.5, 0.5), W, H, upside_down=True)
    check("the window is AF_W_PX x AF_H_PX, centred for a click in the middle",
          (w, h) == (LV.AF_W_PX, LV.AF_H_PX) and abs(x + w / 2 - W / 2) <= 4
          and abs(y + h / 2 - H / 2) <= 2, (x, y, w, h))
    # (0.4, 0.3): far enough in that a 1024-wide window is not pushed back by
    # the edge, so this checks the mirroring alone (the next check, the edge)
    a = LV.af_region((0.4, 0.3), W, H, upside_down=True)
    b = LV.af_region((0.4, 0.3), W, H, upside_down=False)
    check("upside down, a click up and left in the UPRIGHT picture is down and right on "
          "the SENSOR", abs(a[0] + a[2] / 2 - 0.6 * W) <= 4 and abs(a[1] + a[3] / 2 - 0.7 * H) <= 2
          and abs(b[0] + b[2] / 2 - 0.4 * W) <= 4 and abs(b[1] + b[3] / 2 - 0.3 * H) <= 2,
          f"upside down {a}, upright {b}")
    c = LV.af_region((1.0, 0.0), W, H, upside_down=False)
    check("a click at the corner is pushed back inside the sensor, on its 4 x 2 pixel grid",
          0 <= c[0] <= W - c[2] and 0 <= c[1] <= H - c[3] and c[0] % 4 == 0 and c[1] % 2 == 0, c)
    inside = []
    for frac in ((0.94, 0.16), (0.0, 0.0), (1.0, 1.0), (0.5, 0.02), (0.03, 0.6), (0.4, 0.3)):
        y0, y1, x0, x1 = LV.window(H, W, int(frac[0] * W), int(frac[1] * H), LV.CROP_PX)
        ax, ay, aw, ah = LV.af_box(frac, W, H)
        sx, sy, _w, _h = LV.af_region(frac, W, H, upside_down=True)
        inside.append(x0 <= ax and ax + aw <= x1 and y0 <= ay and ay + ah <= y1
                      and (sx, sy) == (W - ax - aw, H - ay - ah) and sx % 4 == 0 and sy % 2 == 0)
    check("wherever the click, the autofocus window lies INSIDE the orange box the page "
          "shows (the strip it replaced ran ~300 px outside it near an edge, 2026-10-15), "
          "and the camera gets the same window turned 180 deg, on its grid", all(inside), inside)

    class FakeStream:
        """A stream holding `n` buffers, handed back one per pop while the
        camera runs (and none once it is stopped)."""

        def __init__(self, n, events, running=True):
            self.n, self.events, self.pushed, self.running = n, events, 0, running

        def timeout_pop_buffer(self, us):
            self.events.append("pop")
            if self.running and self.n > 0:
                self.n -= 1
                return object()
            return None

        def push_buffer(self, buf):
            self.pushed += 1

    class StopCam:
        def __init__(self, events, stream=None):
            self.events, self.stream = events, stream

        def stop_acquisition(self):
            self.events.append("stop")
            if self.stream is not None:
                self.stream.running = False
    ev = []
    st = FakeStream(3, ev)
    clean = LV.close_stream(StopCam(ev, st), st, 3)
    check("close_stream takes EVERY buffer back while the camera still runs, THEN stops it: "
          "nothing left queued for Aravis 0.8.20's cancel loop to hang on, and nothing in "
          "flight to cancel (which killed the Jetson's USB controller, 2026-10-15)",
          clean and ev == ["pop", "pop", "pop", "stop"], ev)
    check("and hands none of them back", st.pushed == 0)
    ev = []
    st = FakeStream(3, ev, running=False)
    t0 = time.monotonic()
    clean = LV.close_stream(StopCam(ev, st), st, 3, limit_s=0.2)
    check("a camera that has stopped sending cannot hand them back: it says so, stops it "
          "anyway, and does not wait past its limit",
          not clean and ev[-1] == "stop" and time.monotonic() - t0 < 0.5, ev[-3:])
    ev = []

    class Joiner:
        def join(self, timeout=None):
            ev.append("join")
    feed = LV.AfFeed(StopCam(ev), 0.004, (0, 0, 1024, 192), 20.0, buffers=2)
    st = FakeStream(2, ev)
    feed.cam.stream = st
    feed.stream, feed.thread, feed.running = st, Joiner(), True
    feed.stop()
    check("AfFeed.stop ends its pop thread FIRST, then takes its buffers back, then stops",
          ev == ["join", "pop", "pop", "stop"] and feed.stream is None, ev)

    class Dev:
        def __init__(self):
            self.calls = []

        def set_string_feature_value(self, name, value):
            self.calls.append((name, value))

    class AutoCam:
        def __init__(self):
            self.convenience = 0

        def set_exposure_time_auto(self, mode):
            self.convenience += 1

        def set_gain_auto(self, mode):
            self.convenience += 1
            raise RuntimeError("No available entry found in <Enumeration> 'GainSelector'")
    vv = bare_viewer()
    vv.cam, vv.dev = AutoCam(), Dev()
    t0 = time.monotonic()
    vv.set_auto(False)
    dt = time.monotonic() - t0
    check("set_auto writes the GenICam names, and never reaches Aravis's gain call that fails "
          "on this camera (it cost 407 ms of retries)",
          vv.dev.calls == [("ExposureAuto", "Off"), ("GainAuto", "Off")]
          and vv.cam.convenience == 0 and dt < 0.05, f"{vv.dev.calls}, {dt * 1e3:.0f} ms")

    class EgCam:
        def get_exposure_time(self):
            return 5000.0

        def get_gain(self):
            return 12.0
    vv.cam, vv._eg_t = EgCam(), 0.0
    held, release = threading.Event(), threading.Event()

    def holder():
        with vv.cam_lock:
            held.set()
            release.wait(2.0)
    th = threading.Thread(target=holder, daemon=True)
    th.start()
    held.wait(1.0)
    t0 = time.monotonic()
    eg = vv._exposure_gain()
    dt = time.monotonic() - t0
    release.set()
    th.join(2.0)
    check("while autofocus holds the camera, the publisher's exposure read does not wait",
          dt < 0.01 and math.isnan(eg[0]), f"{dt * 1e3:.1f} ms")
    vv._eg_t = 0.0
    check("... and reads it once the camera is free", vv._exposure_gain() == (5000.0, 12.0))
    vp = bare_viewer()
    published = []

    def slow_publish(img):
        time.sleep(0.05)
        published.append(int(img[0, 0, 0]))
    vp._publish = slow_publish
    tp = threading.Thread(target=vp._publish_loop, daemon=True)
    tp.start()
    t0 = time.monotonic()
    for k in range(1, 11):
        with vp._latest_cv:
            vp._latest, vp._latest_seq = np.full((4, 4, 3), k, np.uint8), vp._latest_seq + 1
            vp._latest_cv.notify_all()
        time.sleep(0.005)
    hand_dt = time.monotonic() - t0
    time.sleep(0.3)
    vp.running = False
    with vp._latest_cv:
        vp._latest_cv.notify_all()
    tp.join(1.0)
    check("handing 10 frames to a slow publisher costs the camera loop nothing (the loop that "
          "waited on its JPEGs starved the stream, 8.32)", hand_dt < 0.15, f"{hand_dt * 1e3:.0f} ms")
    check("the publisher skips to the newest frame and never goes back to an older one",
          published and published[-1] == 10 and published == sorted(published)
          and len(published) < 10, published)

    print("\n" + ("ALL TESTS PASSED" if all(results)
                  else f"{results.count(False)} of {len(results)} TESTS FAILED"))
    print("NOTE: NO REAL LENS AND NO REAL CHIP. The register map is the public "
          "MAX14574\n      library's; the sweep and the score are tested against "
          "fakes, not the A-25H0,\n      and the camera half of 8.33 was measured on "
          "the robot, not here.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
