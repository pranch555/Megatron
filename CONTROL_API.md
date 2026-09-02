# CONTROL_API.md - the boundary a frontend will attach to

Written 2026-08-12.

> **STATUS 2026-08-18: BUILT. See `WEB_CONSOLE.md`.**
>
> Everything below was implemented in `tank_api.py` (rules 1 and 2, the mode
> arbiter, the snapshot), `webserver.py` (the transport), `world_map.py` plus
> `world_planner.py` (the god's eye view and the routes over it),
> `control_node_v3.py` (the loop) and `web/` (the page). `sim_server.py` runs
> the whole stack against a fake tank on any laptop.
>
> The design below held up: the seams described here were what made the UI an
> afternoon rather than a rewrite. Two things changed in the building, and
> both are recorded in `WEB_CONSOLE.md`:
>
> - **32 rays, and a third channel.** The snapshot below says 32 rays and
>   `ray_valid`, which is right, and it also now carries `ray_low`, the
>   low-obstacle channel the v2 policy trains on.
> - **The speed control is time dilation, not a cap.** The obvious wheel-speed
>   clamp is the mistake `CLAUDE.md` 11.4 records. See `tank_api.py`.

The original note, kept because the reasoning is still the point: **nothing
here was built yet, and it should not have been built yet.** This file existed
so that the control node was written with the right seams the first time, and
a UI could be bolted on later without a rewrite.

The frontend the user wants:

- draw and edit the geofence live
- watch the tank drive, live
- a top-down map with the tank's position and heading on it
- the planned route to the goal drawn on that map
- click anywhere on the map to send the tank there
- drive manually whenever they want
- a god's eye view, so a goal can be set behind an obstacle

None of that is hard. What IS hard is retrofitting it onto a control node that
prints to stdout and takes its settings from `argv`. That is the mistake this
file prevents.

---

## The three rules

Follow these while writing `control_node.py` v2 and the UI becomes an
afternoon's work instead of a rewrite.

### Rule 1: the control loop owns no interface

The 50 Hz loop reads a command queue and writes a state snapshot. It never
prints, never parses arguments mid-run, never knows what a websocket is. Any
frontend, a CLI, a web page, rviz, a replay file, attaches at that one boundary.

```
   commands  --->  [ command queue ]  --->  50 Hz control loop
                                                   |
   frontend  <---  [ state snapshot ]  <-----------+
```

### Rule 2: nothing operational lives in argv

Every value the user might want to change while the tank is running must live in
a runtime config object with a setter, not a startup flag. Today the geofence,
goal, speed cap, arrival radius and stop distance are all `argv`. **The geofence
alone makes this rule non-negotiable**, since the whole point is editing it live.

Keep flags only for things that genuinely cannot change while running: I2C bus,
ROS topic names, log directory.

### Rule 3: the log format IS the state snapshot

If a log line is exactly one state snapshot, then replaying a drive in the UI is
free: the same renderer reads live frames or a file, and no second format ever
needs maintaining. `step_logger.py` already writes JSONL, so this costs nothing
if decided now and is annoying to change later.

---

## Authority and modes

The single most painful thing to retrofit. Decide it now: **who owns the wheels
at this instant?**

| Mode | Wheels driven by | Notes |
|---|---|---|
| `IDLE` | nobody, wheels at zero | the resting state |
| `MANUAL` | operator commands | requires a heartbeat, see below |
| `AUTO` | the policy, chasing planner waypoints | normal autonomous driving |
| `EXPLORE` | the policy, chasing frontier waypoints | mapping |
| `ESTOP` | nobody, latched | cleared only by explicit command |

**Priority: `ESTOP` > `MANUAL` > `EXPLORE` / `AUTO` > `IDLE`.** An operator
taking manual control must always win instantly, without waiting for the policy
to finish anything.

**`safety.py` sits BELOW all of them.** It is not a mode. Every wheel command
from every source passes through it, including manual ones. The existing
watchdogs, the forward hard stop, the speed cap and the latched divergence check
all apply in `MANUAL` too.

**Manual driving needs a heartbeat.** Teleop over a network fails by the network
going away while the last command was "full speed ahead". If no `drive` command
arrives for **300 ms**, the wheels go to zero. Non-negotiable, and trivial if
designed in, awkward if added later.

---

## The state snapshot

One serialisable structure, published at about **10 Hz** (not 50, the UI does
not need every control step, and the frame stays small).

```json
{
  "t": 1234.567,
  "mode": "AUTO",
  "pose":   {"x": 1.24, "y": -0.31, "yaw": 0.42},
  "vel":    {"v": 0.28, "w": -0.05},
  "wheels": {"left": 6.1, "right": 6.4},
  "goal":   {"x": 3.0, "y": 1.0, "heading": null, "reachable": true},
  "path":   [[1.24,-0.31], [1.55,-0.10], "... the wavefront descent ..."],
  "waypoints": [[1.70, 0.02], [2.35, 0.44]],
  "rays": ["32 floats, metres"],
  "ray_valid": ["32 ints, 1 = observed, 0 = never swept"],
  "geofence": {"type": "circle", "cx": 0.0, "cy": 0.0, "r": 4.0},
  "explore": {"active": false, "frontiers_left": 0, "pct_complete": 1.0},
  "safety": {"state": "ok", "reasons": []},
  "battery_mv": 11650,
  "map_rev": 42
}
```

`path` is what makes the route visible on the map, and it comes straight out of
`wavefront.descend()`. `waypoints` are the two the policy is actually chasing,
which is worth drawing separately: seeing those two dots is the fastest way to
understand what the tank is thinking.

---

## The command set

```json
{"cmd": "set_mode",     "mode": "MANUAL"}
{"cmd": "drive",        "v": 0.2, "w": -0.3}
{"cmd": "goto",         "x": 1.5, "y": -0.4, "heading": null}
{"cmd": "cancel"}
{"cmd": "set_geofence", "type": "circle", "cx": 0.0, "cy": 0.0, "r": 4.0}
{"cmd": "explore",      "action": "start"}
{"cmd": "estop",        "on": true}
{"cmd": "save_map",     "name": "lab"}
{"cmd": "load_map",     "name": "lab"}
{"cmd": "clear_map"}
{"cmd": "clear_cloud"}
{"cmd": "cut_cloud",    "planes": [[a, b, c, d], ...], "preview": true}
{"cmd": "undo_cut"}
{"cmd": "clear_cuts"}
```

`cut_cloud` crops the **display** point cloud and nothing else. A voxel is
inside the cut when `a*x + b*y + c*z + d <= 0` holds for every plane, which is
what a rectangle dragged on the console's 3-D view produces (four side planes
plus a near plane through the eye). The cut is a VOLUME and it stays in force:
deleting the points once would be undone by the next scan, since the door that
let the LiDAR see the hallway is still open.

`"preview": true` counts and measures without changing anything, and the
console asks for that first - a frustum dragged at the wrong angle can span the
whole room, and the count is the only guard that does not depend on the
operator being careful. `undo_cut` lifts a cut but **does not put the points
back**; nothing could, they were deleted. It lets the LiDAR fill the space in
again if it looks there.

Nothing steers on the cloud layer (`cloud_map.py`), so no cut can make the tank
drive into anything. The tool for bounding where it may go is `set_geofence`.

`drive` takes `(v, w)` in the same units the policy outputs, so manual and
autonomous commands go down an **identical path** below the arbiter: the same
`wl = (v - w*L/2)/r` arithmetic, the same safety layer, the same bridge. One
code path means manual driving cannot develop its own bugs.

Every command returns an ack, and **`goto` must be able to say no**. If the
clicked point is inside a wall, outside the geofence, or the wavefront comes
back INF, the answer is `{"ok": false, "reason": "unreachable"}` and the UI says
so. Silently accepting an impossible goal and then sitting there is the worst
possible behaviour.

---

## Map transport

The map is big and slow-changing; the state is small and fast. **Send them
separately.**

- an 8 m window at 5 cm is 160 x 160 = 25.6k cells, 25 KB as `uint8`
- a whole 20 x 20 m room is 400 x 400 = 160k cells, 160 KB

So: send the full map on connect and on request, then **deltas** (changed cells
only) at about 2 Hz, with `map_rev` in every state frame so the UI knows whether
it is stale. Two channels per cell: occupancy and observed/unknown, because the
UI must be able to draw "never looked" differently from "clear".

**The god's eye view is the accumulated grid, drawn top-down.** That is not an
extra feature to build; it is what the occupancy grid already is. It shows space
behind obstacles precisely because the grid remembers what the sensor can no
longer see, which is the same property that makes the rear rays trustworthy
after a mapping pass.

### There are TWO map layers, and the header says which

Implemented 2026-08-21. Frames are `b'TMAP' | uint32 header length | JSON
header | RLE payload`, and the header carries **`layer`**:

| `layer` | source | threshold | behaviour |
|---|---|---|---|
| `plan` | `world_map.WorldMap` | occupied at 2.0 | remembers the room; the wavefront routes on it |
| `obs`  | `ray_extractor_v2.OccupancyGridV2` | occupied at 3.0 | forgets in seconds; the policy's rays read it |

They disagree BY DESIGN - a new wall reaches the planner about 1.3 s after
first sight (CLAUDE.md 13.5) - and that disagreement is the most useful thing
the view can show, because it separates "the tank is ignoring a wall" from
"the tank cannot see that wall yet". Drawing only one of them hides it.

Rules that keep the two honest:

- **One cell code space.** `0` unknown, `1` free, `2` occupied, and `3` low
  hazard, which only the `obs` layer emits. One JS decoder reads both.
- **One encoder**, `world_map.rle_encode`, module level for exactly that
  reason.
- **`obs` free space must draw TRANSPARENT.** It is an overlay; painting its
  free cells opaque lays a second floor over the planner's map and destroys
  the comparison. Pinned by `tests/test_frontend.py` running the real
  `app.js` under node.
- **`obs` rolls with the robot**, so its `origin_x`/`origin_y` move even when
  no cell changes. Its revision is a scan counter, not a content hash, or the
  overlay would lag the tank.
- A sender may return one `(rev, header, blob)` or a list of them; the server
  keys "already sent" on `layer`, so an older single-layer backend still
  works unchanged.

---

## Coordinate frames, and clicking on the map

Everything is in the **dock frame** (`RETRAIN_PLAN.md` B.4). The map file, every
stored goal, every inventory record, forever.

A click is in map pixels. The conversion is already written and tested:
`wavefront.GridSpec.cell_to_world()`. **The frontend must use the same
`GridSpec` the control node publishes**, not its own arithmetic, or the two will
drift apart by half a cell and nobody will find it for a week. Publish the spec
(`res`, `origin_x`, `origin_y`, `width`, `height`) alongside the map.

---

## Geofence spec

```json
{"type": "circle",  "cx": 0.0, "cy": 0.0, "r": 4.0}
{"type": "polygon", "points": [[x0,y0], [x1,y1], "..."]}
```

Support **both from the start.** A circle is what gets used for testing, a
polygon is what real rooms are, and adding polygons later means touching the
exploration loop, the planner mask and the UI at once.

Uses:

- frontier exploration ignores frontiers outside it
- `goto` refuses goals outside it
- the planner masks cells outside it as blocked, so no route ever leaves it
- **it is the main containment during testing**, which is its most valuable job
  right now: an unfinished policy cannot drive out of the lab

Store it in the map file so it reloads with the map.

---

## Transport recommendation

A small websocket server on its own thread inside the control node, serving JSON
frames and static files. Reads a lock-protected double-buffered snapshot, pushes
commands onto the queue. No ROS dependency, so the UI keeps working if ROS is
ever dropped, and the browser can be anything on the same network.

Do NOT put web concerns on the 50 Hz thread. The loop must never block on a
socket.

---

## What NOT to build yet

The frontend itself. Rules 1 to 3, the mode arbiter and the snapshot schema are
what matter, and they are cheap while the control node is being written and
expensive afterwards. The actual page can be built any time.
