# Wiring driftwatch into the robot

**Nothing in this repository has been changed to run this.** `driftwatch/` and
`drift_check.py` are additive and no existing file was edited, so the live
integration is described here rather than made. Every change below is small
and each one is written out in full.

The detector runs **on the camera thread**, not on the control thread.
CLAUDE.md 21.4 is the record of what 100 ms on the control thread costs: the
planner ran there, blocked AUTO for 67% of every second, and the policy simply
was not running. `CameraColourWorker` already owns a daemon thread and already
holds `PoseBuffer`, so the detector adds **nothing at all** to the control
loop. Measured cost on the Orin Nano: **29.6 ms p50 / 32.9 ms p90 per pair**,
at one pair every 0.70 s, which is **4.5% of one core of six**.

---

## 1. `camera_client.py`

### 1.1 Construct it

In `CameraColourWorker.__init__`, after `self.mount` is set:

```python
        # The drift watch, or None. It reads the same pose ring the colour
        # path reads and shares the frames the fuse path already decoded, so
        # it costs one ORB detect per 0.7 s on THIS thread and nothing at all
        # on the control thread. `mount` is bound here so the detector uses
        # `colour_fusion.camera_to_odom`, the single definition of that
        # transform, rather than growing a second one.
        self.drift = drift            # a driftwatch.DriftWatch, or None
```

with `drift: Optional["DriftWatch"] = None` added to the signature.

### 1.2 Feed it

In `_once`, immediately after the `if pose is None: ... return` block and
before `if due:`, so that a frame with no pose is not fed:

```python
        if self.drift is not None:
            self._drift_observe(frame, t_node)
```

and the helper, next to `_fuse`:

```python
    def _drift_observe(self, frame: CL.Frame, t_node: float) -> None:
        """Hand the frame to the drift watch. Never raises.

        The pose lookup is the DETECTOR's, not the colour path's: it reads the
        ring at `t + pose_lead_s` because FAST-LIO's estimate is late, and it
        tolerates a wider pose gap because a wrongly interpolated DRIFT sample
        costs a couple of millimetres while a wrongly placed COLOUR sample is
        permanent. See driftwatch/thresholds.py.
        """
        th = self.drift.th
        try:
            gray = cv2.cvtColor(frame.colour_bgr, cv2.COLOR_BGR2GRAY)
            v = self.drift.observe(
                gray, frame.depth_m, frame.intrinsics, t_node,
                lambda t: self.poses.at(t, th.pose_max_gap_s))
        except Exception as e:                    # pragma: no cover
            # A drift watch that throws must not stop the room colouring.
            self.drift_errors += 1
            self.log(f"driftwatch: {type(e).__name__}: {e}")
            return
        if v is None:
            return
        with self._lock:
            self.drift_last = v
        if v.alarming and v is not self._drift_said:
            self._drift_said = v
            self.log(v.message())
```

`cv2` is already a hard dependency of the camera path (`build_camera_worker`
checks for it at startup), so this adds none.

**`_drift_said` must be reset when the level goes back to `ok`**, or a second
episode will be silent. One line in the same place:

```python
        if not v.alarming:
            self._drift_said = None
```

### 1.3 Report it

`stats()` gains, so the console and the drive log can both read it:

```python
            "drift": (None if self.drift is None
                      else self.drift_last.as_event() if self.drift_last
                      else {"level": "no_opinion", "reason": "starting up"}),
```

---

## 2. `control_node_v3.py`

### 2.1 Build it

In `build_camera_worker`, before `CameraColourWorker(...)`:

```python
    drift = None
    if a.drift_watch:
        from driftwatch import DriftWatch, MEASURED
        from colour_fusion import camera_to_odom as _c2o
        drift = DriftWatch(lambda p: _c2o(p, mount), thresholds=MEASURED)
        log("DRIFTWATCH: on. The camera cross-checks FAST-LIO's odometry "
            f"over {MEASURED.window_s:.0f} s windows; alarm at "
            f"{MEASURED.path_gap_m*100:.0f} cm of disagreement held "
            f"{MEASURED.hold_s:.0f} s. Neither instrument is ground truth.")
```

and pass `drift=drift` to the worker. The flag:

```python
    ap.add_argument("--drift-watch", action="store_true",
                    help="cross-check FAST-LIO's odometry against the camera "
                         "and raise an alarm when they disagree. Costs about "
                         "30 ms per 0.7 s on the CAMERA thread and nothing "
                         "on the control thread. Off by default until it has "
                         "run on a drive.")
```

**Do not put a percent sign in that help string** unless it is doubled.
CLAUDE.md 27.6b: a bare `%` in an `add_argument` help makes argparse raise
`TypeError` and takes the WHOLE `--help` output with it, and `--help` is the
one path no test and no drive ever takes.

### 2.2 Log it

In the periodic event block, beside the existing `camera` event:

```python
                        if self.camera is not None and self.camera.drift:
                            d = self.camera.drift_last
                            if d is not None:
                                self.logger.event("drift", **d.as_event())
```

`drift` is its own event kind rather than a per-step field on purpose: these
logs already reach 778 MB for one session (CLAUDE.md 26.4 item 3), and one
event per second is a few kilobytes where a per-step field at 50 Hz is not.

### 2.3 Surface it

`_camera_health()` already returns `c.stats()`, so once `stats()` carries
`drift` (1.3 above) the state channel carries it with no further change and
the console can read `snap.camera.drift.level`.

For the console itself, the smallest useful thing is a chip beside the
existing `cloud-live` one, in `web/app.js`:

| level | chip |
|---|---|
| `ok` | green, `LiDAR/cam agree` |
| `no_opinion` | grey, `camera has no opinion` |
| `watch` | amber, `disagreeing, Nx normal` |
| `drift` / `stationary_drift` | red, the full message |

The state snapshot ships at `STATE_HZ` unconditionally, which is what makes
this readable even when the cloud has stopped updating. That is CLAUDE.md 26's
rule: liveness has to ride something that keeps transmitting.

### 2.4 Startup banner

Print the thresholds the run is using. A drive log that cannot say what
contract it ran under cannot be read afterwards (CLAUDE.md 17.3), and this one
has a measured threshold that will be re-measured.

---

## 3. Getting the alarm to a phone

Asked for, and the honest answer is that this repository should not be the
thing that sends it.

**What exists now.** The alarm reaches three places already: the console's
state channel (live, if the browser is open), the drive log as a `drift`
event, and stdout. None of those reach a phone when nobody is looking.

**What a real push needs, and it is not much.** One outbound HTTP POST from
the Jetson to a service that owns the delivery. Concretely, `ntfy.sh` needs no
account and no key:

```python
    urllib.request.urlopen(urllib.request.Request(
        "https://ntfy.sh/<a-secret-topic-of-your-choosing>",
        data=v.message().encode(), method="POST"), timeout=5)
```

That is the whole integration. Pushover and Telegram are the same shape with
a token. What matters more than the choice:

- **Send it from a thread that is allowed to block**, and give it a timeout.
  The camera thread is not the control thread, but it does own the colour, so
  a 5 s DNS stall would stall the room colouring. A one-slot queue and a
  sender thread is the right shape.
- **Rate limit it, hard.** One notification per episode, not per window. A
  30 s drift produces 30 alarming windows and 30 pushes trains the operator to
  mute the topic, which is CLAUDE.md 16.12 arriving by a different route.
- **The Jetson needs outbound internet.** It is on Tailscale, so it does.
- **The topic name is the only secret.** Anyone who guesses it can read the
  alerts and send fakes. That is acceptable for "your tank's LiDAR drifted"
  and would not be for anything else.

It was not built here because a half-integration is worse than none: a push
path that has never been exercised against a real outage looks identical to
one that works, which is this project's most repeated failure. Build it when
there is a drive to test it against, and test that it ARRIVES.

---

## 4. What to do the first time it runs

1. **Drive honestly, with `--drift-watch` and `--camera-record`.** Then
   re-measure the normal disagreement on that session and compare it with the
   table in `driftwatch/thresholds.py`. One session is one session.

2. **Watch the `no_opinion` rate.** It was 25% on the 2026-09-05 session,
   almost all of it the camera cadence rather than the camera failing (196 of
   201 pairs solved). If it is much higher live, look at `refused` first.

3. **Get an encoder-bearing session.** `drive_v3_2026-09-05_21-25-02` was a
   dry run, so `enc` is null on every step and the third instrument was not
   available for any of this. An armed drive gives the encoders, and the
   encoders are what turn "they disagree" into "the LiDAR is the one that is
   wrong".

4. **Then, and only then, consider acting on it.** Nothing here touches the
   wheels and nothing here should until it has been quiet across several
   honest drives. The obvious next step after that is not an estop: it is to
   stop FOLDING into the cloud while a drift is held, because a drifting pose
   paints the same wall in several places and that damage is permanent.
