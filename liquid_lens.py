"""liquid_lens.py - the weld camera's liquid lens: the I2C driver, and autofocus.

    from liquid_lens import LensControl, find_lens
    lc = LensControl(finder=lambda: find_lens((1, 7)), grab=viewer.fresh_crops)
    lc.start_autofocus()

THE HARDWARE (2026-10-14, WELD_INSPECTION.md 8.31):

    lens     Edmund #33-646, 16 mm, fixed f/5, focus 100 mm to infinity, a
             Corning Varioptic A-25H0 liquid lens inside. It replaces the
             Fujinon HF25SA-1 (WELD_INSPECTION.md 3b).
    driver   Edmund #12-248, a Maxim MAX14574 board: DC power and I2C on one
             4-pin JST, and NO USB, so the Jetson drives it on its I2C header.

FOCUS IS A VOLTAGE. The liquid lens changes shape with the AC voltage the
MAX14574 puts on it, 24.4 to 69.9 V rms in 1024 steps; with the driver off
the lens sits at its rest focus. The camera itself has no focus control
(none of its 318 GenICam nodes, walked 2026-10-14).

THE REGISTER MAP is from github.com/hftsai/MAX14574 (const.py, taken from
Maxim's max14574.h; Analog Devices' datasheet could not be fetched): address
0x77, a 10-bit code per output split into eight high bits (registers 5 to 8)
and two low bits each in register 4, applied by an UPDATE write to register
9. Its step, 0.0445 V a code from 24.4 V, agrees with Corning's A-PE-25H
sheet: "24 V to 70 V, 44 mV steps". All four outputs get the same code; this
is a focus-only lens. Every code written is READ BACK before UPDATE, because
a board on this robot has dropped and truncated I2C writes with no error
(CLAUDE.md 16.4 and 16.12c on main); a code that never reads back is never
applied.

WIRING: the board's JST to the 40-pin header, 3.3 V to pin 1, GND to pin 6,
SDA to pin 27, SCL to pin 28 (I2C bus 1). Check the board's silkscreen for
which wire is which. 3.3 V keeps the I2C lines at the Jetson's own logic
level; the MAX14574 makes the 70 V itself. Bus 7 (pins 3 and 5) is searched
too: the motor board is at 0x34 there, no clash, but that harness has
dropped writes before, which is why bus 1 is the suggestion.

AUTOFOCUS IS A SWEEP: set a code, wait for the lens, score the focus box,
keep the best, then sweep finer around it. The score is focus_terms():
gradient energy with the SENSOR NOISE measured and subtracted, because far
out of focus 96 to 99% of a plain gradient score is noise and it moved 4x
with gain alone on an unchanged scene (measured 2026-10-14). Exposure and
gain are HELD for the sweep, so the noise floor cannot move under it.

THE FAST SWEEP (2026-10-15, WELD_INSPECTION.md 8.33). The first sweep took
13.8 s: 55 points, each waiting 60 ms and then two whole frames of an 8 fps
full-frame stream. fast_autofocus() is the same search on a 200 fps window:
the caller's `fast` feed switches the camera to a 512 x 512 raw window round
the focus box, and the lens is swept through the whole range CONTINUOUSLY,
one code step per frame, up and then back down, with no waiting. A lens
that lags puts the peak late on the way up and early on the way down; the
one lag that makes the two passes agree is the lens's own, fitted every
sweep (fast_autofocus's docstring). A short settled pass round that
estimate, waiting 3 x the measured lag, lands it.

THE MODE BIT IS A WAKE BIT (measured 2026-10-15). USERMODE bit 0, `SM`, is
"no-sleep" in the library's own comments: with it clear the chip sleeps and
drives nothing, however the codes read back. On this robot, setting it made
the chip stop answering for ~3 ms and come back with EVERY register zero, in
all 16 DRIVERCONF settings: the board resets the moment its 70 V boost
starts, which is the supply, not the code. start() now checks the chip is
still awake after waking it and raises LensWontWake when it is not, where it
used to report success and let a 14 s sweep run on a lens that never moved.
"""

from __future__ import annotations

import contextlib
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - tank_venv has it
    cv2 = None

# --- the driver -------------------------------------------------------------
LENS_ADDR = 0x77
LENS_BUSES = (1, 7)            # bus 1 = header pins 27/28, bus 7 = pins 3/5
R_STATUS, R_FAIL, R_TSENSE, R_USERMODE, R_LSB = 0x00, 0x01, 0x02, 0x03, 0x04
R_LLV = (0x05, 0x06, 0x07, 0x08)
R_CMND, R_DRIVERCONF = 0x09, 0x0A
USERMODE_ACTIVE, USERMODE_SM = 0x02, 0x01
CMND_UPD_OUT, CMND_CHK_FAIL = 0x02, 0x01
DRIVERCONF_TS_INT = 0x80
STATUS_LL_TH, STATUS_BST_FAIL = 0x08, 0x04
FAIL_BITS = ((0x40, "open circuit between the outputs (is the lens cable in?)"),
             (0x20, "short circuit between the outputs"),
             (0x10, "COM connection failed"),
             (0x0F, "a lens output connection failed"))
CODE_MAX = 1023
VOLT_MIN, VOLT_PER_CODE = 24.4, 0.0445      # 1023 codes -> 69.92 V
START_CODE = 512              # mid-range until the first autofocus
WRITE_ATTEMPTS = 3

# How long a woken chip is given before it is trusted. Measured 2026-10-15 on
# the board that resets when it wakes: it stops answering ~3 ms after the
# wake write and answers again (all zeros) within 6 ms. 30 ms is 5x that, so
# a chip still awake after it is awake for good.
WAKE_S = 0.03
# A chip that would not stay awake is tried again this often by the watch.
# Each try resets the board once; every 2 s would do that 30 times a minute.
WAKE_RETRY_S = 10.0
WAKE_FAIL_MSG = ("the lens driver resets itself the moment it wakes (its 70 V "
                 "boost starts and the board drops out), so the lens cannot "
                 "move. That is its SUPPLY: check the 3.3 V (pin 1) and GND "
                 "(pin 6) wires to the board are short and firmly seated")

# How long the lens is given to change shape before frames count. NOT
# MEASURED for the A-25H0: nothing fetched gave a settle figure. One frame
# is also thrown away after it (it may have been exposing during the move),
# so the real wait is this plus one frame.
SETTLE_S = 0.06

# The sweep: every 32 codes over the range (33 points), then every 4 codes
# within 48 of the coarse best. The depth of field in codes is unmeasured;
# 32 is a guess that the score's skirt is wider than that, and the fine
# pass is what lands the peak.
AF_COARSE = 32
AF_FINE = 4
AF_SPAN = 48

# Below this the focus box has no detail worth focusing on: detail energy
# under a quarter of the noise energy. With the lens unpowered and far out
# of focus it measured 0.034 to 0.046 over 8 s (2026-10-14), so the floor
# sits 5x above that, and a sweep that never clears it says NOT FOUND
# rather than parking the lens on a noise peak.
DETAIL_FLOOR = 0.25


def code_volts(code: int) -> float:
    return round(VOLT_MIN + VOLT_PER_CODE * int(code), 2)


class LensMissing(RuntimeError):
    pass


class LensWontWake(RuntimeError):
    """The driver answers on I2C but does not stay awake when woken."""


class NoFrames(RuntimeError):
    """The camera stopped delivering frames in the middle of a sweep."""


class LiquidLens:
    """The MAX14574 on I2C. `bus` is a bus number, or an object with
    smbus2's read_byte_data / write_byte_data (the tests' fake chip)."""

    def __init__(self, bus, addr: int = LENS_ADDR):
        if isinstance(bus, int):
            from smbus2 import SMBus
            self.bus_no = bus
            try:
                self.bus = SMBus(bus)
            except (OSError, FileNotFoundError) as e:
                raise LensMissing(f"no I2C bus {bus}: {e}")
        else:
            self.bus_no, self.bus = getattr(bus, "bus_no", None), bus
        self.addr = addr
        try:
            self.bus.read_byte_data(addr, R_USERMODE)
        except OSError as e:
            self.close()
            raise LensMissing(f"nothing answers at 0x{addr:02x} on bus {self.bus_no}: {e}")
        self.code: Optional[int] = None
        self.write_retries = 0
        self.write_failures = 0

    def _w(self, reg: int, val: int) -> None:
        self.bus.write_byte_data(self.addr, reg, val & 0xFF)

    def _r(self, reg: int) -> int:
        return int(self.bus.read_byte_data(self.addr, reg))

    def start(self, code: int = START_CODE) -> bool:
        """Wake the chip, switch the outputs on, apply `code`. Raises
        LensWontWake if the chip does not stay awake: the codes would still
        read back from a sleeping chip, so set_code alone cannot tell."""
        self._w(R_DRIVERCONF, DRIVERCONF_TS_INT)
        try:
            self._w(R_USERMODE, USERMODE_ACTIVE | USERMODE_SM)
        except OSError:
            pass            # a board that resets can NAK the tail of this write
        time.sleep(WAKE_S)
        if not self.awake():
            raise LensWontWake(WAKE_FAIL_MSG)
        return self.set_code(code)

    def stop(self) -> None:
        """Outputs off and the chip asleep: the lens relaxes to its rest
        focus. (USERMODE 0. Writing SM alone would WAKE it, see the module
        docstring.)"""
        try:
            self._w(R_USERMODE, 0x00)
        except OSError:
            pass

    def close(self) -> None:
        close = getattr(self.bus, "close", None)
        if close:
            try:
                close()
            except OSError:
                pass

    def read_codes(self) -> List[int]:
        lsb = self._r(R_LSB)
        return [((self._r(r) << 2) | ((lsb >> (2 * i)) & 0x03)) & 0x3FF
                for i, r in enumerate(R_LLV)]

    def set_code(self, code: int, verify: bool = True) -> bool:
        """All four outputs to `code`, read back, then UPDATE. False, and
        nothing applied, if it never reads back.

        verify=False skips the read-back: 6 writes, ~2.5 ms on bus 1 at
        100 kHz, against ~5 ms with it (measured 2026-10-15). Only the fast
        sweep's moving pass uses it, where one lost code costs one sample;
        every code the lens is LEFT at is written with the read-back."""
        code = min(max(int(code), 0), CODE_MAX)
        lsb = code & 0x03
        for attempt in range(WRITE_ATTEMPTS if verify else 1):
            if attempt:
                self.write_retries += 1
            try:
                self._w(R_LSB, lsb | lsb << 2 | lsb << 4 | lsb << 6)
                for r in R_LLV:
                    self._w(r, code >> 2)
                if verify and self.read_codes() != [code] * 4:
                    continue
                self._w(R_CMND, CMND_UPD_OUT)
                self.code = code
                return True
            except OSError:
                continue
        self.write_failures += 1
        return False

    def awake(self) -> bool:
        """Outputs on AND the chip awake, and the configuration it was given
        still there: a chip that reset reads all zeros. Read twice, 5 ms
        apart, because a resetting board NAKs for a few ms."""
        for attempt in range(2):
            try:
                return (self._r(R_USERMODE) & (USERMODE_ACTIVE | USERMODE_SM)
                        == USERMODE_ACTIVE | USERMODE_SM
                        and self._r(R_DRIVERCONF) == DRIVERCONF_TS_INT)
            except OSError:
                if attempt:
                    raise
                time.sleep(0.005)
        return False

    def active(self) -> bool:
        return self.awake()

    def temperature_c(self) -> Optional[float]:
        raw = self._r(R_TSENSE)
        return round((raw - 127) * 1.6 - 60, 1) if raw > 127 else None

    def faults(self) -> List[str]:
        """The driver's own check: thermal, boost, and the lens connection."""
        self._w(R_CMND, CMND_CHK_FAIL)
        t_end = time.time() + 0.05
        while self._r(R_CMND) & CMND_CHK_FAIL:
            if time.time() > t_end:
                return ["the fault check did not finish"]
            time.sleep(0.002)
        out = []
        st = self._r(R_STATUS)
        if st & STATUS_LL_TH:
            out.append("thermal shutdown")
        if st & STATUS_BST_FAIL:
            out.append("the boost cannot reach its voltage (supply too weak?)")
        fl = self._r(R_FAIL)
        out += [msg for bit, msg in FAIL_BITS if fl & bit]
        return out


def find_lens(buses: Sequence[int] = LENS_BUSES, addr: int = LENS_ADDR) -> Optional[LiquidLens]:
    for b in buses:
        try:
            return LiquidLens(b, addr)
        except LensMissing:
            continue
    return None


# --- the score --------------------------------------------------------------

def gradient_energy(img: np.ndarray) -> float:
    """Mean squared Sobel gradient after a light 3 x 3 blur. Linear in the
    image, so the energy of signal plus independent noise is the sum of the
    two: that is what lets the noise be subtracted."""
    g = cv2.GaussianBlur(np.asarray(img, dtype=np.float32), (3, 3), 0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return float((gx * gx + gy * gy).mean())


def focus_terms(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    """(total, noise), both over brightness squared, from two CONSECUTIVE
    frames of the same box.

    On a still scene a - b holds only noise, with twice one frame's
    variance, so E(a - b) / 2 is the noise's own energy and
    E(a) - E(a - b) / 2 is the detail's. Measured 2026-10-14, lens far out
    of focus: the raw score moved 0.0037 -> 0.0150 from 18 to 24 dB on an
    unchanged scene while the detail term held at 0.00013 to 0.00019 from 0
    to 24 dB. Dividing by the mean squared makes both independent of
    exposure and gain: gradients scale linearly with brightness."""
    a = np.asarray(a, dtype=np.float32)
    m2 = max(float(a.mean()), 1.0) ** 2
    total = gradient_energy(a) / m2
    noise = gradient_energy(a - np.asarray(b, dtype=np.float32)) / 2.0 / m2
    return total, noise


def total_score(a: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32)
    return gradient_energy(a) / max(float(a.mean()), 1.0) ** 2


# --- the sweep --------------------------------------------------------------

def autofocus(move: Callable[[int], None], score: Callable[[], Tuple[float, float]],
              lo: int = 0, hi: int = CODE_MAX, coarse: int = AF_COARSE,
              fine: int = AF_FINE, span: int = AF_SPAN,
              stop: Optional[threading.Event] = None,
              progress: Optional[Callable[[List[list]], None]] = None) -> Dict[str, Any]:
    """Sweep the lens and leave it at the sharpest code.

    move(code) sets the lens and waits for it; score() returns
    (detail, detail_over_noise) of fresh frames. Two verdicts a sweep can
    honestly give besides the best code:
      found  False when even the best point has no detail above the noise
      edge   True when the best is at an END of the swept range: the target
             may be closer than the lens reaches, or the range is clipped
    """
    t0 = time.time()
    seen: Dict[int, Tuple[float, float]] = {}
    curve: List[list] = []

    def at(c: int) -> None:
        if c in seen or (stop is not None and stop.is_set()):
            return
        move(c)
        seen[c] = score()
        curve.append([c, round(seen[c][0], 7), round(seen[c][1], 3)])
        if progress:
            progress(sorted(curve))

    coarse_codes = list(range(lo, hi + 1, coarse))
    if coarse_codes[-1] != hi:
        coarse_codes.append(hi)
    for c in coarse_codes:
        at(c)
    if not seen:
        return {"best": None, "aborted": True, "curve": [], "seconds": 0.0}
    best = max(seen, key=lambda c: seen[c][0])
    for c in range(max(lo, best - span), min(hi, best + span) + 1, fine):
        at(c)
    best = max(seen, key=lambda c: seen[c][0])
    aborted = stop is not None and stop.is_set()
    if not aborted:
        move(best)
    detail, ratio = seen[best]
    return {"best": best, "volts": code_volts(best), "detail": round(detail, 7),
            "detail_x_noise": round(ratio, 3), "found": ratio >= DETAIL_FLOOR,
            "edge": best in (lo, hi), "aborted": aborted, "curve": sorted(curve),
            "points": len(seen), "seconds": round(time.time() - t0, 1)}


# --- the fast sweep -----------------------------------------------------------
#
# The feed it reads (lens_view.Viewer.af_feed on the robot, a virtual-time
# fake in the tests) is duck-typed:
#   now(), sleep(s)                    its clock
#   period_s, exposure_s               the frame period and exposure
#   pop_to_start_s, pop_to_mid_s       how long before a frame was popped its
#                                      exposure started / was half done
#   samples(since)                     [(t_pop, raw score)] popped after `since`
#   wait(since, n, timeout)            the first n of those, blocking; None if
#                                      the camera does not deliver in time
#   pair(since, timeout)               two consecutive grey crops, for the noise

FAST_COARSE = 32        # codes a step in the moving pass: 33 steps over 0..1023
FAST_FINE = 8           # the settled pass: every 8 codes ...
FAST_FINE_SPAN = 16     # ... within 16 of the estimate, 5 points. Measured on the
                        # virtual lens (tests/test_liquid_lens.py group 7), 24
                        # random targets a row: within 2 codes at p90 and worst
                        # case for lags of 0, 10 and 30 ms. A 3-point pass (+-8)
                        # saved 40 ms and missed by up to 9 codes; a third frame
                        # a point bought nothing.
FAST_FINE_WALK = 3      # it may walk on this many steps if its best is at an end
FAST_LOCAL_SPAN = 160   # a REFOCUS sweeps this far either side of the lens's code:
                        # 11 steps a pass instead of 33, and the whole range only
                        # if the peak is not safely inside (fast_autofocus)
FAST_DOWN_SPAN = 256    # the way-down pass covers this far below the code the way
                        # up peaked at: the lens lags, so the way down meets the peak
                        # 2 x lag x rate lower, and at 32 codes a 7 ms frame 256
                        # covers ~28 ms of lag (192 measured short at 20 ms on the
                        # virtual lens). Lower still and it carries on to the end
FAST_FINE_FRAMES = 2    # frames averaged per settled point, and when the moving
FAST_FINE_FRAMES_WEAK = 4   # passes' peak is under FAST_WEAK_PEAK x noise, this many:
FAST_WEAK_PEAK = 20.0       # a dim dark scene on the robot peaked at 9 to 15 x noise
                            # (2026-10-15) against 36 to 93 on a lit box, and its
                            # settled points are that much noisier
WRITE_MIN_S = 0.004     # a write without read-back is ~2.5 ms (measured 2026-10-15)
PRE_S = 0.08            # the lens is sent to the start of the range this long first
TAIL_S = 0.02           # frames kept after a pass's last write ...
TAIL_EXT_S = 0.04       # ... and more while the pass is still sharpening at its end,
TAIL_MAX_S = 0.30       # up to this: a slow lens still arriving near an end of the range
SETTLE_PER_LAG = 3.0    # a first-order lens is within 5% after 3 time constants
SETTLE_MIN_S, SETTLE_MAX_S = 0.005, 0.12
FAST_VERIFY = 0.7       # the final code must score this share of the best seen
# Below this, at the best frame of BOTH moving passes, there is nothing to
# focus on and the sweep stops there. Half DETAIL_FLOOR, because a moving
# frame is smeared by the lens changing during its exposure and reads lower
# than a settled one. Measured 2026-10-15 on the real camera with the lens
# NOT moving (the driver would not wake), 1024 x 192 at 68 fps, five sweeps:
# the best of ~70 moving frames read 0.043 to 0.079 x noise, so the bar sits
# 1.6x above the worst of them.
FAST_NOTHING_FLOOR = DETAIL_FLOOR / 2.0


def _lens_at(marks: List[Tuple[float, int]], t: float, taus: np.ndarray) -> np.ndarray:
    """Where a lens with first-order lag tau would be at time t, for every
    tau at once, given the codes written and when (marks). The lens is
    taken to be settled at the first code when it is written: the caller
    sends it there and waits first."""
    pos = np.full(taus.shape, float(marks[0][1]))
    k = np.where(taus > 0, 1.0 / np.maximum(taus, 1e-9), np.inf)
    for i, (ti, ci) in enumerate(marks):
        if t <= ti:
            break
        t_end = min(marks[i + 1][0], t) if i + 1 < len(marks) else t
        pos = ci + (pos - ci) * np.exp(-(t_end - ti) * k)
    return pos


def _peak_t(pts: List[Tuple[float, float]]) -> Optional[float]:
    """The time a pass was sharpest. pts is (t, detail) in time order: the
    detail is smoothed over 3 frames, the top found, and refined by a
    parabola through log(detail) of the top and its neighbours (exact for a
    Gaussian peak)."""
    if len(pts) < 3:
        return None
    d = np.array([p[1] for p in pts], dtype=np.float64)
    sm = np.convolve(d, np.ones(3) / 3.0, mode="same")
    sm[0], sm[-1] = d[0], d[-1]
    k = int(np.argmax(sm))
    t = pts[k][0]
    if 0 < k < len(pts) - 1 and min(sm[k - 1], sm[k], sm[k + 1]) > 0:
        l0, l1, l2 = np.log(sm[k - 1]), np.log(sm[k]), np.log(sm[k + 1])
        den = l0 - 2.0 * l1 + l2
        if den < 0:
            off = float(np.clip(0.5 * (l0 - l2) / den, -1.0, 1.0))
            nb = k + (1 if off > 0 else -1)
            t = pts[k][0] + abs(off) * (pts[nb][0] - pts[k][0])
    return float(t)


LAG_GRID = np.arange(0.0, 0.2001, 0.0005)   # lens time constants tried, 0..200 ms


def fast_plan(lo: int, hi: int, around: Optional[int] = None,
              coarse: int = FAST_COARSE) -> List[int]:
    """The codes of fast_autofocus's first way up: the whole range, or
    FAST_LOCAL_SPAN either side of `around`. Its first code is where the
    caller puts the lens before the camera's window opens."""
    a, b = lo, hi
    if around is not None:
        a = max(lo, int(around) - FAST_LOCAL_SPAN)
        b = min(hi, int(around) + FAST_LOCAL_SPAN)
    codes = list(range(a, b + 1, coarse))
    if codes[-1] != b:
        codes.append(b)
    return codes


def fast_autofocus(move: Callable[..., None], feed: Any, noise: float,
                   lo: int = 0, hi: int = CODE_MAX, coarse: int = FAST_COARSE,
                   stop: Optional[threading.Event] = None,
                   progress: Optional[Callable[[List[list]], None]] = None,
                   pre_s: float = PRE_S, around: Optional[int] = None) -> Dict[str, Any]:
    """Sweep the lens through lo..hi moving, up then down, then settle it on
    the sharpest code. move(code, verify) sets the lens and returns at once.
    pre_s is how long the lens is given to reach the first code
    (fast_plan(...)[0]) first: 0 when the caller already put it there. Same
    verdicts as autofocus(): found, edge, aborted.

    A REFOCUS: given `around` (the lens's code after an earlier focus), the
    passes cover FAST_LOCAL_SPAN either side of it, and the whole range only
    when the peak is not safely inside that (result "local_missed").

    THE LAG. Each pass gives the TIME it was sharpest. Where the lens WAS at
    that time depends on how fast it follows its codes, so the lens is
    modelled as a first-order lag behind the exact codes written, and the
    one time constant that makes the up and the down pass agree on the
    sharpest code is taken as the lens's own: measured, every sweep. Both
    passes then name the same code, and that is the estimate. Any constant
    error in when a frame was exposed is absorbed into the same constant."""
    t0 = feed.now()
    noise = max(float(noise), 1e-12)
    write_dt = max(feed.period_s, WRITE_MIN_S)
    marks: List[Tuple[float, int]] = []

    def stopped() -> bool:
        return stop is not None and stop.is_set()

    def moving_pass(codes: List[int]) -> List[Tuple[float, float]]:
        """Sweep `codes` one a frame; the frames, lens-lag not yet applied.
        Only a pass that ends at an END OF THE RANGE waits on at its end for
        a lens still arriving: a shortened pass carries on instead (run)."""
        extend = codes[-1] in (lo, hi)
        t_first = None
        for i, c in enumerate(codes):
            if stopped():
                break
            move(c, False)
            t = feed.now()
            marks.append((t, c))
            t_first = t if t_first is None else t_first
            feed.sleep(max(0.0, t_first + (i + 1) * write_dt - feed.now()))
        if t_first is None:
            return []
        feed.sleep(TAIL_S)
        waited = TAIL_S
        while True:
            pts = [(t_pop - feed.pop_to_mid_s, max(s - noise, 0.0))
                   for t_pop, s in feed.samples(t_first)]
            d = [p[1] for p in pts]
            if (not extend or len(d) < 3 or int(np.argmax(d)) < len(d) - 3
                    or waited >= TAIL_MAX_S or stopped()):
                return pts
            feed.sleep(TAIL_EXT_S)       # still sharpening at the end: keep looking
            waited += TAIL_EXT_S

    def failed(curve=()) -> Dict[str, Any]:
        return {"best": None, "aborted": True, "curve": list(curve), "seconds": 0.0,
                "mode": "fast"}

    zero = np.zeros(1)

    def at_end(pts) -> bool:
        d = [x[1] for x in pts]
        return len(d) >= 3 and int(np.argmax(d)) >= len(d) - 3

    def run(codes: List[int]) -> Tuple[list, list]:
        """One way up `codes`, then a way down covering only the peak it
        found, carried on to the bottom of `codes` if the way down is still
        sharpening where it stopped."""
        up = moving_pass(codes)
        tu = _peak_t(up) if not stopped() else None
        if tu is None:
            return up, []
        c_up = int(round(float(_lens_at(marks, tu, zero)[0])))   # commanded then
        top = min(codes[-1], c_up + 2 * coarse)
        bottom = max(codes[0], c_up - FAST_DOWN_SPAN)
        down_codes = list(range(top, bottom, -coarse)) + [bottom]
        down = moving_pass(down_codes)
        if down and bottom > codes[0] and at_end(down) and not stopped():
            rest = list(range(bottom - coarse, codes[0], -coarse)) + [codes[0]]
            down = down + moving_pass(rest)
        return up, down

    def fit(up, down):
        """(tau, estimate, agreement) or None: see THE LAG above."""
        tu, td = _peak_t(up), _peak_t(down)
        if tu is None or td is None:
            return None
        pu, pd = _lens_at(marks, tu, LAG_GRID), _lens_at(marks, td, LAG_GRID)
        j = int(np.argmin(np.abs(pu - pd)))
        return float(LAG_GRID[j]), 0.5 * float(pu[j] + pd[j]), float(abs(pu[j] - pd[j]))

    codes = fast_plan(lo, hi, around, coarse)
    local = around is not None and (codes[0], codes[-1]) != (lo, hi)
    move(codes[0], False)           # the lens travels to the start first
    feed.sleep(pre_s)
    up, down = run(codes)
    frames = len(up) + len(down)
    f = fit(up, down) if not stopped() else None
    local_missed = False
    if local and not stopped():
        peak = max((d for _t, d in up + down), default=0.0) / noise
        inside = f is not None and all(
            end in (lo, hi) or abs(f[1] - end) >= coarse for end in (codes[0], codes[-1]))
        if f is None or peak < FAST_NOTHING_FLOOR or not inside:
            # not safely inside the local window: the whole range after all
            local_missed = True
            codes = fast_plan(lo, hi, None, coarse)
            move(codes[0], False)
            feed.sleep(PRE_S)
            up, down = run(codes)
            frames += len(up) + len(down)
            f = fit(up, down) if not stopped() else None
    if f is None or stopped():
        return failed()
    moving_peak = max(d for _t, d in up + down) / noise
    if moving_peak < FAST_NOTHING_FLOOR:
        # Nothing rose above the noise anywhere in the range: there is no
        # peak to fit a lag to, and a settled pass would only measure noise.
        return {"best": None, "found": False, "aborted": False, "mode": "fast",
                "curve": sorted([[int(round(float(_lens_at(marks, t, zero)[0]))), round(d, 7),
                                  round(d / noise, 3)] for t, d in up + down]),
                "frames": frames, "points": 0, "moving_peak_x_noise": round(moving_peak, 3),
                "fps": round(1.0 / feed.period_s, 1), "seconds": round(feed.now() - t0, 3),
                "local": local and not local_missed, "local_missed": local_missed}
    tau, est, agree = f
    n_frames = FAST_FINE_FRAMES if moving_peak >= FAST_WEAK_PEAK else FAST_FINE_FRAMES_WEAK
    settle = float(np.clip(SETTLE_PER_LAG * tau, SETTLE_MIN_S, SETTLE_MAX_S))
    taus = np.array([tau])
    curve = sorted([[int(round(float(_lens_at(marks, t, taus)[0]))), round(d, 7),
                     round(d / noise, 3)] for t, d in up + down])
    if progress:
        progress(curve)

    seen: Dict[int, float] = {}
    last = [None]

    def settled(c: int) -> float:
        c = min(max(int(c), lo), hi)
        if c in seen:
            return seen[c]
        move(c, True)
        last[0] = c
        # only frames whose exposure STARTED once the lens had settled
        fr = feed.wait(feed.now() + settle + feed.pop_to_start_s, n_frames, 1.0)
        if not fr:
            raise NoFrames("the camera stopped delivering frames")
        seen[c] = max(float(np.mean([s for _t, s in fr])) - noise, 0.0)
        return seen[c]

    centre = int(round(est))
    # ascending: the down pass left the lens at lo, so every move is short
    for o in range(-FAST_FINE_SPAN, FAST_FINE_SPAN + 1, FAST_FINE):
        if stopped():
            break
        settled(centre + o)
    for _ in range(FAST_FINE_WALK):      # best at an end of the window: walk on
        if stopped() or not seen:
            break
        b = max(seen, key=seen.get)
        ends = (min(seen), max(seen))
        if b not in ends or b in (lo, hi):
            break
        settled(b + (FAST_FINE if b == ends[1] else -FAST_FINE))
    if stopped() or not seen:
        return failed(curve)
    b = max(seen, key=seen.get)
    best = b
    lo_n, hi_n = b - FAST_FINE, b + FAST_FINE
    if lo_n in seen and hi_n in seen and min(seen[lo_n], seen[b], seen[hi_n]) > 0:
        l0, l1, l2 = np.log(seen[lo_n]), np.log(seen[b]), np.log(seen[hi_n])
        den = l0 - 2.0 * l1 + l2
        if den < 0:
            best = int(round(b + FAST_FINE * float(np.clip(0.5 * (l0 - l2) / den, -1, 1))))
    best = min(max(best, lo), hi)
    detail = settled(best)
    if detail < FAST_VERIFY * seen[b]:         # the fit was wrong: take the sample
        best, detail = b, seen[b]
    if last[0] != best:                        # leave the lens ON the answer
        move(best, True)
        last[0] = best
    ratio = detail / noise
    return {"best": best, "volts": code_volts(best), "detail": round(detail, 7),
            "detail_x_noise": round(ratio, 3), "found": ratio >= DETAIL_FLOOR,
            "edge": best in (lo, hi), "aborted": False, "curve": curve,
            "points": len(seen), "frames": frames, "mode": "fast",
            "lag_ms": round(tau * 1000.0, 1), "lag_fit_codes": round(agree, 1),
            "settle_ms": round(settle * 1000.0, 1), "fps": round(1.0 / feed.period_s, 1),
            "estimate": round(est, 1), "seconds": round(feed.now() - t0, 3),
            "frames_per_point": n_frames, "moving_peak_x_noise": round(moving_peak, 1),
            "local": local and not local_missed, "local_missed": local_missed}


# --- the controller a page drives ---------------------------------------------

class LensControl:
    """Finds the driver (and finds it again if it is unplugged), takes focus
    commands, and runs autofocus on its own thread.

    grab(n, skip) returns n grey crops of the focus box from frames that
    arrived after the call, after throwing `skip` away, or None.
    hold() freezes exposure and gain for the sweep and returns a callable
    that restores them; None leaves the exposure alone.
    fast(), when given, is a context manager that switches the camera to a
    fast window and yields the feed fast_autofocus() reads (see there), and
    gives the camera back on exit. Without it, or if the camera refuses the
    switch, autofocus is the slow sweep through grab()."""

    def __init__(self, finder: Callable[[], Optional[LiquidLens]],
                 grab: Callable[..., Optional[List[np.ndarray]]],
                 hold: Optional[Callable[[], Callable[[], None]]] = None,
                 lo: int = 0, hi: int = CODE_MAX, log: Callable[[str], None] = print,
                 on_moved: Optional[Callable[[], None]] = None,
                 fast: Optional[Callable[[], Any]] = None):
        self.finder, self.grab, self.hold, self.fast = finder, grab, hold, fast
        self.lo, self.hi, self.log, self.on_moved = lo, hi, log, on_moved
        self.lock = threading.RLock()
        self.lens: Optional[LiquidLens] = None
        self.info: Dict[str, Any] = {"present": False}
        self.af: Dict[str, Any] = {"state": "idle"}
        self._noise = 0.0
        self._wake_retry_at = 0.0
        self._focused = False           # a focus succeeded: the next is a refocus
        self._stop = threading.Event()
        self._af_thread: Optional[threading.Thread] = None
        self._watch: Optional[threading.Thread] = None

    def start_watch(self, period_s: float = 2.0) -> "LensControl":
        def loop():
            while not self._stop.is_set():
                if self.af.get("state") != "running":
                    self.poll()
                self._stop.wait(period_s)
        self._watch = threading.Thread(target=loop, name="lens-watch", daemon=True)
        self._watch.start()
        return self

    def _wont_wake(self, lens: LiquidLens, msg: str) -> None:
        """The chip answers but will not stay awake: say so ONCE, keep it
        asleep, and do not try again for WAKE_RETRY_S."""
        try:
            lens.stop()
        except OSError:
            pass
        lens.close()
        if self.info.get("error") != msg:
            self.log(f"   liquid lens: {msg}")
        self.info = {"present": True, "awake": False, "error": msg,
                     "bus": lens.bus_no, "addr": f"0x{lens.addr:02x}"}
        self._wake_retry_at = time.monotonic() + WAKE_RETRY_S

    def poll(self) -> None:
        """One look: find the driver if absent, refresh its readings if not."""
        with self.lock:
            if self.lens is None:
                if time.monotonic() < self._wake_retry_at:
                    return
                lens = self.finder()
                if lens is None:
                    return
                try:
                    ok = lens.start(START_CODE)
                    faults = lens.faults()
                except LensWontWake as e:
                    self._wont_wake(lens, str(e))
                    return
                except OSError as e:
                    lens.close()
                    self.info = {"present": False, "error": f"found, then lost: {e}"}
                    return
                self.lens = lens
                self.log(f"   liquid lens driver found: bus {lens.bus_no}, 0x{lens.addr:02x}"
                         + ("" if ok else " (its first write did not read back)"))
                if faults:
                    self.log("   lens driver reports: " + "; ".join(faults))
                self.info = {"present": True, "awake": True, "faults": faults}
            try:
                temp, awake = self.lens.temperature_c(), self.lens.awake()
            except OSError as e:
                self.log(f"   liquid lens driver lost: {e}")
                self.lens.close()
                self.lens = None
                self.info = {"present": False, "error": f"lost: {e}"}
                return
            if not awake:                # it reset since it was woken
                lens, self.lens = self.lens, None
                self._wont_wake(lens, WAKE_FAIL_MSG)
                return
            self.info.update(present=True, awake=True, bus=self.lens.bus_no,
                             addr=f"0x{self.lens.addr:02x}", code=self.lens.code,
                             volts=code_volts(self.lens.code) if self.lens.code is not None else None,
                             temp_c=temp, active=awake,
                             write_retries=self.lens.write_retries,
                             write_failures=self.lens.write_failures)

    def set(self, code: Optional[int] = None, step: Optional[int] = None) -> Optional[int]:
        """Manual focus. None, and nothing done, with no driver or mid-sweep."""
        if self.af.get("state") == "running":
            return None
        with self.lock:
            if self.lens is None:
                return None
            target = code if code is not None else (self.lens.code or 0) + int(step or 0)
            self.lens.set_code(target)
            self.info.update(code=self.lens.code, volts=code_volts(self.lens.code or 0))
            got = self.lens.code
        if self.on_moved:
            self.on_moved()
        return got

    def _move(self, code: int) -> None:
        with self.lock:
            self.lens.set_code(code)
        time.sleep(SETTLE_S)

    def _move_quick(self, code: int, verify: bool = True) -> None:
        """For the fast sweep: write and return, no waiting."""
        with self.lock:
            self.lens.set_code(code, verify=verify)

    def _score(self) -> Tuple[float, float]:
        crops = self.grab(1, skip=1)
        if not crops:
            # FOUND 2026-10-14 (8.32): this used to score the missing frame
            # 0.0 and carry on, so a stalled camera ran a sweep of zeros for
            # minutes and could have parked the lens anywhere.
            raise NoFrames("the camera stopped delivering frames")
        detail = max(total_score(crops[0]) - self._noise, 0.0)
        return detail, (detail / self._noise if self._noise > 0 else 0.0)

    def start_autofocus(self, full: bool = False) -> Tuple[bool, str]:
        """full=True sweeps the whole range even after a good focus."""
        with self.lock:
            if self.lens is None:
                return False, self.info.get("error") or "the liquid lens driver is not connected"
            if self.af.get("state") == "running":
                return False, "an autofocus is already running"
            self.af = {"state": "running", "curve": []}
        self._af_thread = threading.Thread(target=self.run_autofocus, kwargs={"full": full},
                                           name="lens-af", daemon=True)
        self._af_thread.start()
        return True, "started"

    def _run_slow(self) -> Optional[Dict[str, Any]]:
        """The 2026-10-14 sweep: 55 points, two frames each, on whatever the
        preview stream delivers. The noise floor is measured ONCE, from a
        pair of frames, with exposure and gain held."""
        restore = self.hold() if self.hold else None
        try:
            pair = self.grab(2, skip=1)
            if not pair or len(pair) < 2:
                self.af = {"state": "failed", "msg": "no frames from the camera"}
                return None
            _t, self._noise = focus_terms(pair[0], pair[1])
            return dict(autofocus(self._move, self._score, lo=self.lo, hi=self.hi,
                                  stop=self._stop, progress=lambda c: self.af.update(curve=c)),
                        mode="slow")
        finally:
            if restore:
                try:
                    restore()
                except Exception as e:  # noqa: BLE001 - the camera may refuse once
                    self.log(f"   could not give exposure back to auto: {e}")

    def _run_fast(self, ctx, around: Optional[int] = None) -> Dict[str, Any]:
        """The fast sweep. The lens is sent to its first code BEFORE the
        camera switches, so it travels while the stream starts (160 ms
        measured) instead of after; and since it is then still, the window's
        own first frames give the noise pair, with no wait for more."""
        t0 = time.monotonic()
        self._move_quick(fast_plan(self.lo, self.hi, around)[0], True)
        with contextlib.ExitStack() as stack:
            try:
                feed = stack.enter_context(ctx)
            except Exception as e:  # noqa: BLE001 - the camera refused the switch
                self.log(f"   autofocus: no fast window ({e}); the slow sweep instead")
                stack.pop_all()
                return self._run_slow()
            pair = feed.pair(0.0, 1.0)
            if not pair:
                raise NoFrames("the camera stopped delivering frames")
            _t, self._noise = focus_terms(pair[0], pair[1])
            waited = time.monotonic() - t0          # the lens has been there this long
            res = fast_autofocus(self._move_quick, feed, self._noise, lo=self.lo, hi=self.hi,
                                 stop=self._stop, progress=lambda c: self.af.update(curve=c),
                                 pre_s=max(0.0, PRE_S - waited), around=around)
            res["sweep_s"] = res.get("seconds")
            res["camera"] = feed.describe() if hasattr(feed, "describe") else None
            res["seconds"] = round(time.monotonic() - t0, 3)     # press to focused
        res["seconds_total"] = round(time.monotonic() - t0, 3)   # and the picture back
        return res

    def run_autofocus(self, full: bool = False) -> Dict[str, Any]:
        """Autofocus in the calling thread: the fast sweep when a fast feed
        was given and the camera takes the switch, the slow one otherwise.
        After a good focus it is a REFOCUS round the lens's code unless
        full=True (fast_autofocus's `around`)."""
        self.af = {"state": "running", "curve": []}
        with self.lock:
            start_code = self.lens.code if self.lens is not None else None
        around = start_code if (self._focused and not full) else None
        res: Optional[Dict[str, Any]] = None
        try:
            ctx = None
            if self.fast is not None:
                try:
                    ctx = self.fast()
                except Exception as e:  # noqa: BLE001 - the camera refused the switch
                    self.log(f"   autofocus: no fast window ({e}); the slow sweep instead")
            res = self._run_fast(ctx, around) if ctx is not None else self._run_slow()
            if res is None:
                return self.af
            with self.lock:
                awake = self.lens is not None and self.lens.awake()
            if not awake:
                raise LensWontWake(WAKE_FAIL_MSG)
        except LensWontWake as e:
            self.af = {"state": "failed", "msg": f"{e}. Nothing was focused."}
            with self.lock:
                if self.lens is not None:
                    lens, self.lens = self.lens, None
                    self._wont_wake(lens, str(e))
            return self.af
        except OSError as e:
            self.af = {"state": "failed", "msg": f"the lens driver stopped answering: {e}"}
            return self.af
        except NoFrames as e:
            with self.lock:
                if self.lens is not None and start_code is not None:
                    self.lens.set_code(start_code)
                    self.info.update(code=self.lens.code, volts=code_volts(self.lens.code))
            self.af = {"state": "failed",
                       "msg": f"{e}: stopped, the lens is back at code {start_code}. "
                              f"Try again once the picture is moving."}
            self.log(f"   autofocus: {self.af['msg']}")
            return self.af
        nothing = ("nothing to focus on in the focus box (blank, too dark, or nothing "
                   "there): click something with edges and try again")
        if res.get("best") is None:
            with self.lock:
                if self.lens is not None and start_code is not None:
                    self.lens.set_code(start_code)
            self.af = dict(res, state="failed",
                           msg=nothing if res.get("aborted") is False
                           else "stopped before it measured anything")
        elif not res["found"]:
            self.af = dict(res, state="failed",
                           msg="nothing to focus on in the focus box (blank, too dark, or "
                               "nothing there): click something with edges and try again")
        else:
            self._focused = True
            msg = f"sharpest at code {res['best']} ({res['volts']} V)"
            if res["edge"]:
                msg += (": the END of the range, so the target may be closer than the "
                        "lens reaches (0.1 m), or the range is clipped")
            self.af = dict(res, state="done", msg=msg)
        with self.lock:
            if self.lens is not None:
                try:
                    self.info["faults"] = self.lens.faults()
                except OSError:
                    pass
                self.info.update(code=self.lens.code, volts=code_volts(self.lens.code or 0))
        if self.on_moved:
            self.on_moved()
        extra = (f", {self.af.get('frames')} frames moving, lens lag {self.af.get('lag_ms')} ms"
                 + (", refocus" if self.af.get("local") else
                    ", refocus missed: whole range" if self.af.get("local_missed") else "")
                 if self.af.get("mode") == "fast" else "")
        self.log(f"   autofocus ({self.af.get('mode', '-')}): {self.af.get('msg')} "
                 f"({self.af.get('points', 0)} settled points, {self.af.get('seconds', 0)} s{extra})")
        return self.af

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return {"lens": dict(self.info), "af": dict(self.af)}

    def close(self) -> None:
        self._stop.set()
        for t in (self._af_thread, self._watch):
            if t is not None and t.is_alive():
                t.join(timeout=3.0)
        with self.lock:
            if self.lens is not None:
                self.lens.stop()
                self.lens.close()
                self.lens = None
