"""cloud_map.py - the LiDAR's own map: every point it has ever returned,
voxelised, accumulated, carved by what the sensor can currently see, coloured
by the camera when there is one, and streamed to the console as a delta.

WHAT THIS IS AND WHAT IT IS NOT.

    world_map.WorldMap      2-D, 5 cm, three states, the 0.07-0.48 m BAND
                            only. It is what the wavefront routes on and it
                            is the tank's opinion about where it may drive.
    ray_extractor_v2        2-D, rolling, forgets in seconds. What the policy
                            reads.
    CloudMap (this file)    3-D, every height, remembers everything it has
                            not been shown to be wrong about. It is not an
                            opinion about anything and NOTHING STEERS ON IT.
                            It exists so a human can see the room the way
                            rviz shows it.

The two grids above deliberately throw away 90% of the cloud - the floor, the
ceiling, the top of every table, the whole of a person above knee height -
because the policy has no use for it and the band is what it was trained on.
That discarded majority is exactly what makes a room legible to a person, so
this keeps it, and keeps it separately, where it cannot leak into the sensing
path. `CloudMap.add()` is called with the same cloud the grid gets and its
output goes to one place: the browser.

WHY VOXELS AND NOT POINTS. The L2 returns about 20 000 points per scan at
10 Hz. Ten seconds of that is 2 million points, most of them the same
centimetre of the same wall measured again. Quantising to a voxel and keeping
each voxel once turns an unbounded stream into a bounded surface: a 6 x 5 m
room at 4 cm settles at roughly 100 000 voxels and then stops growing, because
the room stops having new surface in it.

-- WHAT CHANGED, AND WHY IT HAD TO ---------------------------------------

This file used to be strictly APPEND-ONLY: nothing was ever deleted, and at
`MAX_VOXELS` it stopped publishing new geometry permanently and silently
(CLAUDE.md 26). Three things follow from that and all three are now fixed
here rather than worked around:

  a person walking past was welded into the room forever
  a box that moved left a ghost where it used to be
  the cap was a cliff, because nothing could ever be given back

THE RULE THAT SHAPES THE FIX, and it is the one this project has already
paid for twice: **contradiction, not silence.** CLAUDE.md 20.21 records a
fix that was written, tested and REVERTED inside an hour - fading cells the
sensor cannot currently see. It kills phantoms and it also erases the far
wall of every room the tank drives away from, because *blindness cannot
distinguish a phantom from a real wall behind the tank*. So a voxel here is
only ever retired when a ray that should have struck it demonstrably passed
through it instead. Every scan splits the map three ways:

    in view, something returned there        refresh, stamp last-seen
    in view, CLEAR LINE, nothing returned    evidence against it
    NOT in view                              UNTOUCHED. Frozen. Not decayed.

"In view" alone is not enough and that is the whole trap. A voxel can sit
inside the sensor cone and be hidden behind a wall; retiring it because the
sensor looked that way and did not see it deletes everything behind every
wall in the room. The delete condition needs a clear LINE OF SIGHT, which is
the 3-D analogue of what `ray_extractor_v2._visibility` does in 2-D.

HOW THE LINE OF SIGHT IS COMPUTED, AND WHY IT IS NOT A MARCH. `_visibility`
bins returns by azimuth, takes the nearest per bin as where that ray stopped,
and marches the free space up to it. Marching in 3-D would be
bins x steps: at 0.5 degree bins that is 259 200 rays of up to 600 steps, a
hundred million points per scan, to answer a question about at most a few
hundred thousand voxels. So this does the same test from the other end. It
bins the scan's returns by (azimuth, elevation), keeps the NEAREST range per
bin exactly as `_visibility` does, and then asks of each voxel that already
exists: what bin are you in, and did something return NEARER than you along
it? That is the identical predicate - "a beam in this direction stopped
beyond me" - evaluated at the voxels rather than sampled along the ray. It is
O(voxels) instead of O(bins x steps), and it cannot skip a voxel between two
march samples.

It is conservative in both directions, which is what makes it safe:

  bins coarser than a voxel   the nearest return in the bin is nearer than
                              the true stop for that exact bearing, so fewer
                              voxels are judged clear. Under-carves.
  a bin with NO return        never used at all, exactly as `_visibility`
                              refuses to mark a bin the body blanks. So the
                              157.5 degree rear blind arc, and everything
                              outside the vertical FOV, is simply UNTOUCHED.

WHY RETIREMENT IS GRADUAL. A single contradiction is not enough, and the
reason is measured: the real rosette grazes a 5 cm chair leg about one scan
in four (`S.THIN_HIT_PROB` 0.25; conveyor legs at 1.8-3.2 m measured at 17%,
CLAUDE.md 13.4b). On the three scans in four that miss it, a ray in the leg's
own bin reaches the wall behind and the leg is a "clear line". Deleting on one
miss would delete every chair leg in the room, every scan. So the evidence
accumulates the same way the occupancy grid's does - `CARVE_DECAY` IS
`ray_extractor.UNCONFIRMED_DECAY`, imported rather than retyped - and the
arithmetic is written out beside `CARVE_FLOOR`.

WHY PROBATION, AND WHY IT IS TWO TESTS. A person must never reach the
browser at all, not "reach it and get carved a second later". Every voxel
carries `hits` (scans where a return landed in it) and `looks` (scans where
it was in view with a clear line, so a return WOULD have landed in it had
anything been there). A wall has hits ~ looks. A person passing has hits
stop while looks keep climbing. Publishing needs BOTH `PROMOTE_HITS` hits and
a `PROMOTE_RATIO` hit rate, and the two catch different people: the count
stops someone walking through, the ratio stops someone who crosses the same
spot ten times in a minute. Derivations are beside each constant.

WHY COLOUR IS A SEPARATE CALL. The camera is not built (REALSENSE_PLAN.md
section 18.5 puts the colour cloud first in the build order, on a Raspberry
Pi at the far end of an Ethernet link). `colour()` takes points and RGB and
accumulates a running mean with a sample count, and it can only ever colour a
voxel that ALREADY EXISTS. Colour never creates geometry - a camera that is
wrong about where it is looking must produce a wrongly coloured room, never
an invented one.

WHY THE WIRE GREW SLOTS. A voxel now occupies a SLOT, and a retired slot's
index is broadcast in the frame's `dead` list rather than the array being
compacted under the client's feet. Slots are never reused within an epoch, so
a client that is behind cannot apply a retirement to the wrong voxel. See
VOX16C_CONTRACT.md, which is agreed with the browser half.

THE CURSOR IS OPAQUE. It used to be `epoch * EPOCH_STRIDE + count`, an int.
It is now `(that int, how many retirements this client has been told about)`,
because the two streams advance independently: a frame that retires ten
voxels and adds none has the same add-cursor as the frame before it, and a
server that deduplicated on the add-cursor alone would never deliver a single
deletion. webserver.py stores it and hands it back without looking inside it,
which is the only thing it has ever done with it.

LIVE AND LOCKED. `LOCKED` freezes the map completely: no folding, no
carving, no colouring. It is what a saved artifact is, and what a page that
is being looked at rather than driven wants. `save()` and `load()` write and
read that artifact.

AND IT DOES NOT RUN ON THE CONTROL THREAD. `submit()` copies the array, wakes
a daemon thread and returns; `add()` does the work over there. The single
worst driving fault this project has measured was a planner spending 100 ms
per call on the control thread while the motor board sat latched on its last
command (CLAUDE.md 21.4, and 22.12 for the fix). A layer that exists to be
LOOKED AT does not get to spend any of that budget, and the `cloudm` stage in
control_node_v3's `tms` table is the copy and nothing else.

AND THE OPERATOR CAN CUT REGIONS OUT OF IT. An open door lets the LiDAR see
half the hallway, and that half is noise on a picture of the room. `cut()`
takes a convex volume as half-space planes - which is what a rectangle dragged
on the console's 3-D view produces - deletes the voxels inside it and KEEPS
deleting them, because the door is still open and a one-off deletion would be
undone by the next scan. See the note beside MAX_CUTS.

Cuts change the PICTURE and nothing else. Nothing steers on this map, so a cut
cannot make the tank drive into anything; the tool for restricting where it may
drive is the geofence in tank_api.py, which is a different thing in a different
file on purpose.

`delta()` is called from the web server's own writer threads. The lock between
all three is this module's problem.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Derived, never retyped. These three files are the deployment side of the
# stack and import cleanly on the Jetson; nothing here reaches back into them.
from sensor_fan import SENSOR_FORWARD_OFFSET_M
from floor_plane import LIDAR_HEIGHT_M
from ray_extractor import HIT_MAX, SELF_RADIUS, UNCONFIRMED_DECAY

# 4 cm. Finer than the 5 cm occupancy grid on purpose: this layer exists to be
# LOOKED AT, and the thing a person reads off a point cloud is shape. Halving
# it quadruples the voxel count for a room, so it is a real cost, not a knob to
# turn idly - see `--cloud-voxel`.
VOXEL_M = 0.04

# The levelled odom frame has the floor at z = 0 (floor_plane.py fits it every
# scan). Below the floor is either noise or a hole; above 4 m is somebody
# else's ceiling. Both ends are clamps against a bad floor fit turning one
# scan into a stripe of voxels a hundred metres tall.
Z_MIN_M = -0.60
Z_MAX_M = 4.00

# Range from the ROBOT, not from the sensor: this is a sanity clamp, not a
# sensor model, and the 5.75 cm difference between the two origins is far
# below anything it is defending against. The L2's useful range is about 10 m
# indoors and the returns past that are mostly noise and glass.
MAX_RANGE_M = 12.0

# -- PROBATION -------------------------------------------------------------
#
# The L2 scans at 10 Hz. Everything below that is expressed in scans is
# expressed against this, so a different sensor moves one number.
SCAN_HZ = 10.0

# A person walking. 1.2 m/s is an ordinary indoor walking pace and 0.40 m is
# a body's width across the direction of travel, so a given 4 cm voxel column
# has a person standing in it for
#
#     PERSON_BODY_M / PERSON_SPEED_MS = 0.40 / 1.2 = 0.333 s
#
# which at SCAN_HZ is 3.33 scans, i.e. AT MOST 4 consecutive scans in which
# that column returns anything. Requiring one more than that is what makes a
# walking person structurally incapable of reaching the browser, and it costs
# PROMOTE_HITS / SCAN_HZ = 0.5 s of latency on a piece of real furniture,
# which is the whole price of the guarantee.
#
# It is written as the arithmetic rather than as the number, because this
# project's rule (CLAUDE.md 13.6b) is that a bare constant can only be
# TRUSTED while a constant with its derivation beside it can be CHECKED - and
# checking is what has caught every one of these.
PERSON_SPEED_MS = 1.2
PERSON_BODY_M = 0.40
PERSON_SCANS = int(math.ceil(PERSON_BODY_M / PERSON_SPEED_MS * SCAN_HZ))   # 4
PROMOTE_HITS = PERSON_SCANS + 1                                            # 5
PROMOTE_LATENCY_S = PROMOTE_HITS / SCAN_HZ                                 # 0.5

# The name the rest of the tree already imports. It was 2 while nothing could
# ever be deleted and a stray voxel was forever; it is the promotion
# threshold now, and there is one threshold, not two.
MIN_HITS = PROMOTE_HITS

# A thin object is GRAZED, not seen. Conveyor legs at 1.8-3.2 m were hit in
# 17% of scans measured live 2026-08-19, and the simulator models the same
# thing as `S.THIN_HIT_PROB` 0.25 (CLAUDE.md 13.4b). So the hit RATE of a
# real, permanent, thin object is as low as 0.17, and any ratio test that
# refuses to publish below that refuses to publish chair legs.
THIN_HIT_PROB = 0.17

# Publish only when hits/looks reaches this. It sits BELOW the measured
# thin-object rate above, so a chair leg still promotes, and far above the
# rate a person achieves by repeatedly crossing the same spot: someone who
# walks through a given voxel five times in a minute leaves hits 5 against
# looks 600, a rate of 0.008, which is 12x under this bar. The count test
# alone would have published them on the fifth crossing.
PROMOTE_RATIO = 0.10

# -- CARVING ---------------------------------------------------------------
#
# Evidence against a voxel accumulates exactly the way evidence against an
# occupancy cell does, and the constant is IMPORTED from there rather than
# chosen again here: one contradiction multiplies the score by CARVE_DECAY,
# one return adds 1.0 up to CARVE_MAX.
CARVE_DECAY = UNCONFIRMED_DECAY          # 0.80
CARVE_MAX = HIT_MAX                      # 5.0

# The floor a score has to fall through before the voxel is retired. It is
# set by the thin object, not by the ghost, because deleting a chair leg is
# the expensive mistake and losing a ghost half a second later is not.
#
#   A thin object hit once every g scans settles into a sawtooth with peak
#   1 / (1 - CARVE_DECAY**g) and TROUGH peak * CARVE_DECAY**(g-1). At the
#   measured worst rate THIN_HIT_PROB 0.17 the mean gap is g = 5.9, so:
#
#       peak   = 1 / (1 - 0.8**6)   = 1.355
#       trough = 1.355 * 0.8**5     = 0.444
#
#   0.20 is 2.2x below that trough, so a real thin object never reaches it.
#
#   A ghost - a person who stood still long enough to publish, or a box that
#   was moved - starts at CARVE_MAX and needs
#
#       log(0.20 / 5.0) / log(0.80) = 14.4  ->  15 consecutive contradictions
#
#   which is 1.5 s at SCAN_HZ. That is the whole latency of forgetting
#   something that has genuinely gone, and it is paid only where the sensor
#   is actively looking through the space.
CARVE_FLOOR = 0.20

# A voxel is judged clear only if the nearest return along its own bearing is
# further than the voxel's own far corner PLUS the sensor's range noise. Half
# the diagonal of a cube of side `res` is res*sqrt(3)/2, and the L2's range
# noise is 14.5 mm 1-sigma (`S.RAY_NOISE_STD_M`), taken at 2 sigma here so a
# wall measured 3 cm long one scan does not carve its own front face.
RANGE_NOISE_M = 0.0145
CARVE_MARGIN_SIGMA = 2.0

# Nothing inside the tank's own body radius is carved or trusted. This IS the
# cloud filter the sensing path uses (`ray_extractor.SELF_RADIUS`), imported,
# because the two are answering the same question about the same returns.
# Note it is measured there from the ROTATION CENTRE and used here as a range
# from the SENSOR, which sits 5.75 cm further forward. The difference makes
# this slightly the more cautious of the two at every bearing, and the whole
# job of the number is to refuse to reason about the near field at all.
CARVE_MIN_M = SELF_RADIUS                # 0.20

# Angular bins for the depth image the carve test reads. 0.5 degrees is 2.6 cm
# at 3 m, so at the ranges an indoor room lives at a bin is FINER than a 4 cm
# voxel and the nearest-per-bin range is the true stop for that bearing. Past
# about 4.6 m a bin is wider than a voxel and the test starts under-carving,
# which is the safe direction. Cost is one float32 per bin per scan:
# 720 x 360 = 259 200 bins, 1.0 MB, allocated and thrown away per scan.
CARVE_BIN_DEG = 0.5

# MOST BINS ARE EMPTY, AND THAT IS PHYSICS, NOT A BUG. The L2 is a rosette of
# rings, not a raster: about 20 000 returns spread over roughly 360 x 90
# degrees is one return per 1.6 square degrees, a mean spacing of 1.27 deg,
# against 0.5 deg bins. Left alone, nine bins in ten have nothing in them and
# almost nothing is ever carved - the ghost stays and the operator is told the
# feature works.
#
# So the depth image is MIN-FILTERED over a window this wide before it is
# read. An empty bin inherits its neighbour's range and a populated one takes
# the nearest of its neighbourhood, and BOTH of those move the stop NEARER,
# which makes the clear test harder to satisfy, not easier. The filter can
# therefore only ever under-carve, which is the direction that keeps walls.
# 2.5 degrees is two mean spacings across, which is what it takes for a bin to
# reliably have a return somewhere in its window.
#
# The visible cost is at a silhouette: a voxel within 2.5 deg of the edge of a
# nearer object inherits that object's range and is not carved. That is a
# 13 cm halo at 3 m in which ghosts survive, and it is the price of not
# deleting the object itself.
CARVE_FILL_DEG = 2.5

# -- CAPS ------------------------------------------------------------------
#
# A hard ceiling on memory, not a tuning value. 400 000 voxels is about 4.8 MB
# of index arrays plus the tracking arrays, and it is four times what a room
# this size settles at. Reaching it means something is wrong - a drifting
# estimator smearing the room, or a floor fit that has come loose - so it is
# reported rather than silently forgotten.
#
# It is no longer a CLIFF, which is the CLAUDE.md 26 fault: carving gives
# slots back, so a map at the cap recovers as the room is re-looked-at rather
# than never publishing again. `full` still rides the telemetry, because
# reaching it still means something upstream is wrong.
MAX_VOXELS = 400_000

# Voxels per wire frame. At 2 Hz and 10 bytes each this caps the cloud layer
# at about 240 kB/s while a fresh room is filling in, and it self-throttles: a
# truncated frame leaves the client's cursor behind the total, so the next tick
# sends the rest. Steady state in a mapped room is a few hundred voxels a
# frame, i.e. nothing.
MAX_PER_FRAME = 24_000

# Retirements per wire frame. They ride the JSON header as a list of ints, so
# 8192 of them is about 60 kB of header against the 240 kB of payload the
# frame is already allowed. A client behind by more than that catches up on
# the following frames; slots are never reused within an epoch, so arriving
# late cannot apply a retirement to the wrong voxel.
MAX_DEAD_PER_FRAME = 8192

# A resend of this many voxels takes MAX_PER_FRAME / MAP_HZ = under half a
# second, which nobody notices. Below it, compaction stays prompt and tidy;
# above it, DEAD_COMPACT_MIN applies and interruptions become rare.
CHEAP_RESEND_VOXELS = 24_000

# Rebuild the slot array when this much of it is dead. Straight out of the
# contract: a full 400k resend at MAX_PER_FRAME and MAP_HZ 2.0 is about 8.5 s,
# so compaction is rare on purpose.
DEAD_COMPACT_FRAC = 0.25

# ...BUT A BIG MAP WAITS FOR THIS MANY DEAD SLOTS FIRST, and the reason is
# that CARVE CHURN IS INHERENT rather than a fault.
#
# Measured against the real class, a parked tank in a room that never changes:
#
#    identical rays every scan, no noise       0 voxels/s carved
#    identical rays, 1.45 cm range noise      63
#    RESAMPLED rays every scan, no noise     706
#    resampled rays + 1.45 cm noise         1277      <- a real LiDAR
#
# A spinning sensor does not put its beams in the same places twice, so the
# nearest return in an angular bin moves between scans and voxels are carved
# and re-observed continuously. The robot measured 1592/s, which is that
# number and not a symptom of anything.
#
# Every carve retires a slot and every re-observation appends a new one, so
# `_dead` grows at that rate forever. At DEAD_COMPACT_FRAC alone a 123k-voxel
# room compacted every EIGHT SECONDS, and each compaction bumps the epoch and
# makes every browser redownload the whole room - which is what an operator
# sees as the cloud dropping everything and rescanning. Reported 2026-09-04
# and measured at 159 resets in a 21-minute drive.
#
# The resend costs `live / (MAX_PER_FRAME * MAP_HZ)` seconds, so it scales
# with the map while the memory saved by compacting does not. This is
# therefore an ABSOLUTE floor: a small map still tidies promptly, because its
# resend is a fraction of a second and nobody sees it, while a room-sized map
# waits until the waste is worth the interruption. 250 000 slots is about
# 6.5 MB of index arrays, and at the measured churn it is minutes between
# resets instead of seconds.
#
# IT IS NOT HIDING A FAULT. The signal that detects a drifting estimator is
# the VOXEL COUNT against the size of the room (see MAX_VOXELS), which this
# does not touch. The carve rate was never that signal.
DEAD_COMPACT_MIN = 250_000

# Published voxels re-issued per scan to carry a colour change. The wire has
# an ADD stream and a DEAD list and no MODIFY, so a colour arriving after a
# voxel was published reaches the client as "retire that slot, append it
# again with its colour". 2000 per scan is 20 000 a second at SCAN_HZ, so a
# camera sweep that colours a whole 100k room converges in about 5 s, and the
# control thread is not involved in any of it.
REISSUE_PER_SCAN = 2000

# How many colour samples make a voxel FULLY coloured on the wire. The `a`
# byte of vox16c is a blend factor, not a sample count: the shader draws
# `mix(height_ramp, camera_colour, a/255)`, so a voxel needs `a` near 255 to
# show the colour the camera actually saw.
#
# IT USED TO BE `min(count, 255)`, WHICH IS 255 REISSUES PER VOXEL. Every
# added sample changed the byte, every change retired a slot and appended a
# new one, and a room being coloured therefore churned until every voxel had
# been seen 255 times. Measured: a 114k-voxel room coloured at 5 Hz bumped the
# epoch every 3.8 s, and each bump costs a 2.4 s full redownload - so the
# console spent 63% of its life refilling and looked like it was rescanning
# the room over and over, which is exactly what it was doing.
#
# 8 is chosen against the OTHER count that matters: `PROMOTE_HITS` is 5 scans
# of LiDAR evidence before a voxel is published at all, so asking for a
# comparable handful of camera looks before it is fully coloured is the same
# order of confidence. A real camera puts several pixels in one 4 cm voxel per
# frame, so this is one or two frames in practice, and the byte then STOPS
# CHANGING - which is what lets the reissue gate in `colour()` go quiet.
#
# It does not weaken REALSENSE_PLAN 3.2's "one bad glance cannot overwrite a
# well-seen voxel": that is the running MEAN's `k / new_n` weight, which uses
# the full unsaturated count and is untouched.
COLOUR_FULL_N = 8

# -- CUTS ------------------------------------------------------------------
#
# The operator can delete a region of the cloud from the console: an open door
# lets the LiDAR see half the hallway and that half is noise on the picture.
#
# A CUT IS A VOLUME, NOT A LIST OF DELETED POINTS, and that distinction is the
# whole design. Deleting points once would be undone by the very next scan,
# because the door is still open and the LiDAR still sees through it. So a cut
# is stored, applied to the voxels already published AND to every scan that
# arrives afterwards, and it stays in force until the operator lifts it.
#
# The shape is a CONVEX VOLUME given as half-space planes: a voxel is inside
# when `a*x + b*y + c*z + d <= 0` holds for EVERY plane. That is what a
# rectangle dragged on the console's 3-D view produces (four side planes plus
# a near plane through the eye), and it is also general enough to express a
# box, a slab or a wedge without a second code path.
#
# THE PLANES ARE EVALUATED AT VOXEL CENTRES, in both places - the rebuild of
# what is already published and the filter on incoming scans. If those two
# disagreed by so much as half a voxel, a cut would keep a rim of points alive
# along its own boundary and look like a cut that "nearly" worked.
MAX_CUTS = 16
MAX_PLANES = 12

# Cursor packing. rev = epoch * EPOCH_STRIDE + n_sent, so a stale cursor from
# before a clear can never be mistaken for a valid one. Both halves stay whole
# inside a float64, which is what JSON gives us.
EPOCH_STRIDE = 1 << 32

# Voxel indices travel as int16 triples. At VOXEL_M that is +/- 1310 m, which
# is not a limit anything here will meet; the assert exists so that if someone
# sets --cloud-voxel 0.001 the failure is a refusal rather than a wrapped
# coordinate drawing a wall in the wrong county.
_I16_MIN, _I16_MAX = -32768, 32767

# The xyz a RETIRED slot is written with inside an ADD block. A slot can die
# before every client has been sent it, and the client indexes its array by
# slot, so the row cannot simply be skipped.
#
# IT IS A RESERVED INDEX, NOT MERELY AN UNLIKELY ONE. `dead` is PAGED at
# MAX_DEAD_PER_FRAME, so a sentinel row can legitimately arrive several frames
# before its slot is named in a `dead` list, and in that window the sentinel is
# the ONLY thing telling a client not to draw it. A decoder that drew it would
# put a point 1310 m away and fold it into the height bounds, flattening the
# colour ramp across the whole room and fitting the view to a box a kilometre
# wide - a viewer that looks entirely normal while drawing something the robot
# never measured, which is CLAUDE.md 13.7 item 4 and 15.7 for the third time.
#
# So the value is refused on INPUT rather than being assumed rare: `add()` and
# `colour()` accept indices strictly greater than _I16_MIN, which costs one
# voxel plane at 1310 m from the origin and makes the sentinel unambiguous.
_DEAD_XYZ = _I16_MIN

# Key packing for the dedupe set: (ix, iy, iz) -> one int64. 21 bits each,
# offset to unsigned, which covers +/- 1 048 576 voxels per axis - four
# thousand times the int16 wire range, so the wire is always the binding
# constraint and this can never be the thing that overflows first.
_KEY_OFF = 1 << 20
_KEY_BITS = 21

# -- STATES ----------------------------------------------------------------
#
# LIVE folds scans, carves and colours. LOCKED does none of those: it is a
# frozen artifact, which is what a saved map is and what a page being looked
# at rather than driven wants. The distinction is one flag and it is checked
# in exactly one place per entry point, so there is no second path to keep
# in step.
STATE_LIVE = "live"
STATE_LOCKED = "locked"
STATES = (STATE_LIVE, STATE_LOCKED)

# -- SOURCE, WHICH IS A DIFFERENT AXIS FROM STATE AND MUST NOT BE CONFLATED
#
# STATE says whether THIS map is still folding scans. SOURCE says WHERE THE
# MAP CAME FROM, and the console offers the two as separate pickable layers:
#
#   live    the map the robot is building right now, this second
#   built   one built offline on another machine and imported - slower,
#           better, and not the robot's current opinion about the room
#
# A live map can be LOCKED and still be the live layer, which is exactly why
# one flag cannot carry both. They ride different layer names so the web
# server's per-client bookkeeping - which is keyed on header["layer"] - can
# hold a cursor for each, and so a console can draw one, the other, or both.
SOURCE_LIVE = "live"
SOURCE_BUILT = "built"
SOURCES = (SOURCE_LIVE, SOURCE_BUILT)
LAYER_LIVE = "cloud"
LAYER_BUILT = "cloud_built"

SAVE_VERSION = 1


def parse_planes(raw: Any) -> np.ndarray:
    """A client's plane list -> (k, 4) float64, or ValueError saying why.

    Refusal is the point. A malformed plane set does not draw wrongly, it
    DELETES wrongly, and there is no undo that brings a point back - lifting a
    cut only lets the LiDAR fill the space in again. So every failure mode
    that can be named here is named here rather than reaching numpy as a NaN.
    """
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"planes are not numbers: {exc}") from None
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError("planes must be a list of [a, b, c, d]")
    if not (1 <= arr.shape[0] <= MAX_PLANES):
        raise ValueError(f"a cut needs 1 to {MAX_PLANES} planes, got {arr.shape[0]}")
    if not np.isfinite(arr).all():
        raise ValueError("a plane has a non-finite coefficient")
    norms = np.linalg.norm(arr[:, :3], axis=1)
    if (norms < 1e-9).any():
        # A zero normal is not a plane. Left alone it is either "everything"
        # or "nothing" depending on the sign of d, which is the difference
        # between a no-op and deleting the room.
        raise ValueError("a plane has a zero normal")
    # Normalised, so `d` is a distance in metres and two clients that sent the
    # same plane at different scales store the same numbers.
    return arr / norms[:, None]


def parse_cursor(cursor: Any) -> Tuple[int, int]:
    """Whatever the web server handed back -> (add_rev, retirements_seen).

    The cursor is OPAQUE to webserver.py: it stores what `delta()` returned
    and gives it back unchanged. It has to carry two numbers because the ADD
    stream and the DEAD stream advance independently - a frame that retires
    ten voxels and adds none leaves the add half unchanged, and a server
    deduplicating on that half alone would deliver no deletions at all, ever.

    An int is still accepted so that 0, and any cursor written down before
    retirements existed, mean "I have seen nothing".
    """
    if cursor is None:
        return 0, 0
    if isinstance(cursor, (tuple, list)):
        if len(cursor) == 0:
            return 0, 0
        rev = int(cursor[0])
        dead = int(cursor[1]) if len(cursor) > 1 else 0
        return rev, max(0, dead)
    return int(cursor), 0


def _inside(planes: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    """(n,) bool: which points satisfy EVERY half-space of one cut."""
    if xyz.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    d = xyz @ planes[:, :3].T + planes[:, 3]
    return np.all(d <= 0.0, axis=1)


# The worker's mailbox holds ONE scan. A display map that is a scan behind is
# indistinguishable from one that is not; a control loop that is a scan behind
# is 80 ms of a policy not deciding. So a scan arriving while the previous one
# is still being folded in REPLACES it and the drop is counted, rather than
# queueing and letting a slow host build an unbounded backlog of stale room.
_MAILBOX = 1

_N_AZ = int(round(360.0 / CARVE_BIN_DEG))
_N_EL = int(round(180.0 / CARVE_BIN_DEG))
_FILL_R = max(1, int(round(0.5 * CARVE_FILL_DEG / CARVE_BIN_DEG)))


def _conf_byte(cn: np.ndarray) -> np.ndarray:
    """Sample count -> the vox16c `a` byte, in ONE place.

    Three call sites computed `min(cn, 255)` independently, and a fourth
    comparing against them had to reproduce it exactly or the reissue gate
    would fire forever on a byte that never changed. That is the shape of
    defect this project has recorded ten times, so it is a function.
    """
    scale = 255.0 / float(COLOUR_FULL_N)
    return np.minimum(cn.astype(np.float32) * scale, 255.0).astype(np.uint8)


def _min_filter(a: np.ndarray, r: int) -> np.ndarray:
    """Separable (2r+1)-square minimum over an (az, el) image.

    Separable because a box minimum is: min over the rows of the min over the
    columns. 4r shifted comparisons instead of (2r+1)^2, which is 4 passes
    over a 259 200-element array rather than 25.

    Azimuth WRAPS - it is a circle - and elevation CLAMPS, because rolling the
    pole round to the other pole would let a return below the robot claim to
    occlude something above it.
    """
    m = a.copy()
    for d in range(1, r + 1):
        np.minimum(m, np.roll(a, d, axis=0), out=m)
        np.minimum(m, np.roll(a, -d, axis=0), out=m)
    out = m.copy()
    for d in range(1, r + 1):
        np.minimum(out[:, d:], m[:, :-d], out=out[:, d:])
        np.minimum(out[:, :-d], m[:, d:], out=out[:, :-d])
    return out


class CloudMap:
    """Accumulating, self-carving 3-D voxel map of the LiDAR, for display only.

    Two ways in, and the difference matters:

        submit()   hand a scan to the BACKGROUND WORKER and return. This is
                   what the 50 Hz control loop calls, and it costs a copy.
        add()      fold a scan in on the calling thread. Tests, offline
                   replay, and the worker itself.

    THE CONTROL THREAD MUST NOT DO THIS WORK. Folding a scan costs a few
    milliseconds and carving costs a few more, against a 20 ms loop period, on
    a robot whose single worst driving fault to date was a planner taking
    100 ms on the control thread while the board sat latched on its last
    command (CLAUDE.md 21.4, 22.12). A display feature has no business
    spending any of that budget, so it does not: `submit()` copies the array
    and wakes a daemon thread, and that copy is the whole of the loop's bill.

    Thread-safe throughout: `add()`/`clear()`/`colour()` mutate under the
    lock, `delta()` and `stats()` read under it.
    """

    def __init__(self, res: float = VOXEL_M, *,
                 z_min: float = Z_MIN_M, z_max: float = Z_MAX_M,
                 max_range_m: float = MAX_RANGE_M,
                 min_hits: int = MIN_HITS,
                 promote_ratio: float = PROMOTE_RATIO,
                 max_voxels: int = MAX_VOXELS,
                 max_keys: Optional[int] = None,
                 carve: bool = True,
                 source: str = SOURCE_LIVE,
                 built_at: Optional[float] = None):
        if not (res > 0.0):
            raise ValueError("res must be positive")
        # The wire is int16 voxel indices, so a resolution fine enough to
        # overflow it has to be refused HERE, where the number is still
        # readable, rather than 40 m from the dock where it wraps.
        if res * _I16_MAX < 40.0:
            raise ValueError(
                f"res {res} m gives only +/-{res * _I16_MAX:.1f} m of int16 "
                "wire range; use a coarser voxel")
        self.res = float(res)
        self.z_min = float(z_min)
        self.z_max = float(z_max)
        self.max_range_m = float(max_range_m)
        self.min_hits = max(1, int(min_hits))
        self.promote_ratio = float(promote_ratio)
        self.max_voxels = int(max_voxels)
        self.carve_enabled = bool(carve)
        # Half the voxel diagonal plus two sigma of range noise. Written as
        # the arithmetic so a coarser voxel moves it without anyone noticing
        # that it should have.
        self.carve_margin_m = (0.5 * math.sqrt(3.0) * self.res
                               + CARVE_MARGIN_SIGMA * RANGE_NOISE_M)
        # Every voxel ever SEEN is tracked, published or not, because that is
        # what the promotion tests count against. Unpublished speckle is now
        # BOUNDED rather than merely small: a probation voxel that is looked
        # through and not seen decays exactly like a published one and is
        # dropped from tracking at CARVE_FLOOR. The ceiling stays for the
        # case where nothing is ever looked at twice.
        self.max_keys = int(max_keys if max_keys is not None
                            else 3 * self.max_voxels)

        self._lock = threading.Lock()
        self.epoch = 0
        self.state = STATE_LIVE
        if source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
        self.source = source
        # Seconds since the epoch, or None for a map that is being built now.
        # The console shows it because "this room was scanned at 14:02" and
        # "this room is being scanned" are different claims and a picture that
        # cannot tell them apart is the one that gets trusted wrongly.
        self.built_at = None if built_at is None else float(built_at)

        # -- the SLOT arrays. Index = slot. THE ORDER IS THE PROTOCOL: a
        # client's cursor is an index into these, so nothing may ever be
        # reordered or removed without bumping the epoch. A retired slot stays
        # in place with `_slive` False and its index in `_dead`.
        self._svox = np.zeros((4096, 3), dtype=np.int32)
        self._srgb = np.zeros((4096, 3), dtype=np.uint8)
        self._sconf = np.zeros(4096, dtype=np.uint8)
        self._slive = np.zeros(4096, dtype=bool)
        self._skey = np.zeros(4096, dtype=np.int64)
        self._n = 0                     # slots in use, live or dead
        self._n_live = 0
        self._dead: List[int] = []      # retired slots, in retirement order
        self._dirty = np.zeros(4096, dtype=bool)   # colour changed since sent

        # -- the TRACKING arrays, sorted by packed key. Parallel rather than a
        # dict for the same reason as before: membership is a searchsorted,
        # never 20 000 python lookups.
        self._keys = np.zeros(0, dtype=np.int64)
        self._cxyz = np.zeros((0, 3), dtype=np.float64)   # voxel centres, m
        self._hits = np.zeros(0, dtype=np.uint16)
        self._looks = np.zeros(0, dtype=np.uint32)
        self._score = np.zeros(0, dtype=np.float32)
        self._slot = np.zeros(0, dtype=np.int32)          # -1 = unpublished
        self._seen = np.zeros(0, dtype=np.float64)        # last-seen, seconds
        self._rgb = np.zeros((0, 3), dtype=np.float32)    # running mean
        self._cn = np.zeros(0, dtype=np.uint16)           # colour samples

        self.dropped = 0                # voxels refused because a cap was hit
        self.carved = 0                 # voxels retired by contradiction
        # Operator cuts, oldest first. Each is (k, 4) normalised planes plus
        # the bookkeeping the console shows: how many voxels it removed when
        # it landed, and the box that spanned them.
        self._cuts: list = []
        self.cut_removed = 0            # voxels deleted by cuts, ever
        self.scans = 0
        self.scans_dropped = 0          # scans the worker was too busy for
        self.points_seen = 0
        self.coloured = 0               # colour samples fused, ever
        self.fold_ms = 0.0              # last add() wall cost, milliseconds

        self._mail: Optional[Tuple[np.ndarray, Optional[Tuple[float, float]],
                                   Optional[float], Optional[float]]] = None
        self._mail_lock = threading.Lock()
        self._wake = threading.Event()
        self._closing = False
        self._worker: Optional[threading.Thread] = None
        # The last stats() answer, for `stats(block=False)`. Seeded here,
        # while nothing else can hold the lock, so a non-blocking caller
        # always has something to fall back on.
        self._stats_cache: Dict[str, Any] = {}
        self.stats()

    # -- the control loop's half --------------------------------------------

    def submit(self, points: np.ndarray, robot_xy=None, yaw=None,
               sensor_z=None) -> bool:
        """Queue a scan for the worker. Never blocks, never raises.

        Returns True if it was queued, False if it replaced an unprocessed
        scan (counted as `scans_dropped`) or if there was nothing to queue.

        `yaw` is the robot's heading in radians. It is what places the sensor
        ahead of the centre of rotation, and WITHOUT IT THERE IS NO CARVING -
        a viewpoint that is not known cannot say what it looked through. That
        is a refusal, not a guess: see `_sensor_origin`.

        THE COPY IS DELIBERATE. `take_cloud()` hands the same array to the
        occupancy grid a line later; nothing downstream mutates it today, and
        relying on that across a thread boundary is a race waiting for someone
        to add an in-place normalisation. 20 000 points is 240 kB and about
        50 us, against the milliseconds it buys back.
        """
        if points is None:
            return False
        try:
            p = np.array(points, dtype=np.float32, copy=True)
        except (TypeError, ValueError):
            return False
        if p.ndim != 2 or p.shape[1] != 3 or p.shape[0] == 0:
            return False
        xy = None if robot_xy is None else (float(robot_xy[0]), float(robot_xy[1]))
        yw = None if yaw is None else float(yaw)
        sz = None if sensor_z is None else float(sensor_z)
        self._ensure_worker()
        replaced = False
        with self._mail_lock:
            replaced = self._mail is not None
            self._mail = (p, xy, yw, sz)
            # `scans_dropped` IS GUARDED BY `_mail_lock`, NOT BY `_lock`, AND
            # THAT IS THE WHOLE POINT. It used to be incremented under the map
            # lock - which the worker holds for the ENTIRE fold - so submit()
            # blocked for the rest of the fold in exactly the case the counter
            # exists to record: the worker being busy. Measured on the Orin
            # with a 100k-voxel map: median 0.11 ms but p95 214 ms and max 255,
            # against a 20 ms control period. A statistics counter had turned
            # the one call that must never block into a 255 ms stall on the
            # 50 Hz thread, which is CLAUDE.md 21.4 exactly.
            #
            # The mailbox lock is only ever held for the three statements in
            # this block and the swap in `_run`, so it cannot be held long by
            # anything. `stats()` reads this counter under the same lock.
            if replaced:
                self.scans_dropped += 1
        self._wake.set()
        return not replaced

    def _ensure_worker(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        with self._mail_lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._closing = False
            self._worker = threading.Thread(target=self._run, name="cloud_map",
                                            daemon=True)
            self._worker.start()

    def _run(self) -> None:
        while not self._closing:
            if not self._wake.wait(0.25):
                continue
            self._wake.clear()
            while True:
                with self._mail_lock:
                    job, self._mail = self._mail, None
                if job is None:
                    break
                try:
                    self.add(job[0], job[1], job[2], job[3])
                except Exception:                       # noqa: BLE001
                    # A display layer must never take the process with it.
                    # The counters below still move, so a stuck cloud is
                    # visible as `scans` not advancing rather than as silence.
                    pass

    def close(self, timeout: float = 1.0) -> None:
        """Stop the worker. Idempotent; safe to call from a `finally`."""
        self._closing = True
        self._wake.set()
        w = self._worker
        if w is not None and w.is_alive():
            w.join(timeout)
        self._worker = None

    def drain(self, timeout: float = 2.0) -> None:
        """Block until the mailbox is empty. FOR TESTS, not for the loop."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self._mail_lock:
                empty = self._mail is None
            if empty:
                return
            time.sleep(0.002)

    # -- LIVE / LOCKED -------------------------------------------------------

    def set_state(self, state: str) -> str:
        """LIVE folds and carves; LOCKED freezes the map completely.

        LOCKED is what a saved artifact is. It stops `add()`, `colour()` and
        every carve, so the picture on the page cannot change under a person
        who is reading it. It does NOT stop `delta()` - a locked map still has
        to reach a client that has not seen it - and it does not stop `cut()`,
        because cropping a frozen artifact is the one edit that is still
        meaningful on one.
        """
        s = str(state).lower()
        if s not in STATES:
            raise ValueError(f"state must be one of {STATES}, got {state!r}")
        with self._lock:
            self.state = s
        return s

    @property
    def locked(self) -> bool:
        return self.state == STATE_LOCKED

    @property
    def layer(self) -> str:
        """The wire layer name. Derived from the source, never typed twice."""
        return LAYER_BUILT if self.source == SOURCE_BUILT else LAYER_LIVE

    # -- the work itself -----------------------------------------------------

    def _sensor_origin(self, robot_xy, yaw, sensor_z):
        """(sx, sy, sz) the scan was taken from, or None if it is not known.

        FAST-LIO publishes the SENSOR pose and control_node_v3 subtracts the
        offset to reach the chassis, so this adds it back rather than typing a
        second number: `SENSOR_FORWARD_OFFSET_M` is measured from the centre
        of rotation, which is what `(x, y)` is. The height is the measured
        sensor height above the floor, and the floor is at z = 0 by
        construction because floor_plane.py fits it every scan.

        RETURNING None IS THE POINT when the caller did not say. A carve is a
        claim about what a particular viewpoint could see; a viewpoint that is
        guessed at produces deletions that are guessed at, and this map's one
        hard rule is that nothing is ever invented.
        """
        if robot_xy is None or yaw is None:
            return None
        x, y = float(robot_xy[0]), float(robot_xy[1])
        return (x + SENSOR_FORWARD_OFFSET_M * math.cos(float(yaw)),
                y + SENSOR_FORWARD_OFFSET_M * math.sin(float(yaw)),
                LIDAR_HEIGHT_M if sensor_z is None else float(sensor_z))

    @staticmethod
    def _bins(dx, dy, dz):
        """(range, bin index) of a set of vectors from the sensor."""
        rng = np.sqrt(dx * dx + dy * dy + dz * dz)
        az = np.arctan2(dy, dx)
        el = np.arctan2(dz, np.hypot(dx, dy))
        ia = np.floor((az + math.pi) / (2.0 * math.pi) * _N_AZ).astype(np.int64)
        ie = np.floor((el + 0.5 * math.pi) / math.pi * _N_EL).astype(np.int64)
        np.clip(ia, 0, _N_AZ - 1, out=ia)
        np.clip(ie, 0, _N_EL - 1, out=ie)
        return rng, ia * _N_EL + ie

    def _depth_image(self, p: np.ndarray, sensor) -> Optional[np.ndarray]:
        """Nearest return per angular bin, +inf where nothing came back.

        This is `ray_extractor_v2._visibility`'s "the nearest return in a bin
        is where that ray stopped", in two angles instead of one. A bin with
        no return stays +inf and is never used for anything, which is what
        keeps the rear blind arc and the vertical FOV edges UNTOUCHED rather
        than claimed as empty.

        It is built from EVERY return, not from the height-clamped subset the
        map is built from, because a ceiling above `z_max` still blocks a beam
        and pretending otherwise would say a ray reached past it.
        """
        sx, sy, sz = sensor
        rng, b = self._bins(p[:, 0] - sx, p[:, 1] - sy, p[:, 2] - sz)
        ok = np.isfinite(rng) & (rng >= CARVE_MIN_M)
        if not ok.any():
            return None
        rng, b = rng[ok], b[ok]
        near = np.full(_N_AZ * _N_EL, np.inf, dtype=np.float32)
        # Scatter-minimum without np.minimum.at, which is a ufunc.at and runs
        # at about a microsecond an element - 20 ms for one scan, on a budget
        # of 100 ms for the whole fold. Sorting by (bin, range) and taking the
        # first of each run is the same answer in a tenth of the time.
        order = np.lexsort((rng, b))
        bs, rs = b[order], rng[order]
        first = np.empty(bs.size, dtype=bool)
        first[0] = True
        np.not_equal(bs[1:], bs[:-1], out=first[1:])
        near[bs[first]] = rs[first]
        return _min_filter(near.reshape(_N_AZ, _N_EL), _FILL_R).reshape(-1)

    def add(self, points: np.ndarray, robot_xy=None, yaw=None,
            sensor_z=None) -> int:
        """Fold one cloud in. Returns the number of voxels newly PUBLISHED.

        `points` is (N, 3) odom-frame XYZ with the floor at z = 0 - the exact
        array `OccupancyGridV2.update` is given, unfiltered. This keeps the
        heights that one throws away, which is the entire point of it.

        Fully vectorised on purpose. The obvious version - a python loop over
        the scan's unique keys against a set - is correct and costs 7.3 ms per
        scan, which is a third of a control period. Nothing here is per-point
        python, and nothing here runs on the control thread at all.
        """
        if points is None or self.locked:
            return 0
        t_start = time.perf_counter()
        p = np.asarray(points, dtype=np.float32)
        if p.ndim != 2 or p.shape[1] != 3 or p.shape[0] == 0:
            return 0

        z = p[:, 2]
        keep = (z >= self.z_min) & (z <= self.z_max)
        if robot_xy is not None:
            dx = p[:, 0] - float(robot_xy[0])
            dy = p[:, 1] - float(robot_xy[1])
            keep &= (dx * dx + dy * dy) <= (self.max_range_m ** 2)
        n_kept = int(keep.sum())

        sensor = self._sensor_origin(robot_xy, yaw, sensor_z)
        near = None
        if sensor is not None and self.carve_enabled:
            near = self._depth_image(p, sensor)

        uk = np.zeros(0, dtype=np.int64)
        if n_kept:
            idx = np.floor(p[keep] * (1.0 / self.res)).astype(np.int64)
            # Anything the wire cannot express is dropped here rather than
            # wrapping into a wall somewhere impossible. STRICTLY greater
            # than _I16_MIN: that index is reserved as the dead-row sentinel,
            # and a real voxel wearing it would be indistinguishable from a
            # retired slot. See _DEAD_XYZ.
            ok = np.all((idx > _I16_MIN) & (idx <= _I16_MAX), axis=1)
            if not ok.all():
                idx = idx[ok]
            if idx.shape[0]:
                # np.unique collapses the scan's own repeats - a wall a metre
                # away is hit by dozens of beams landing in one voxel - before
                # anything else touches them. 20 000 points become 2 000 to
                # 8 000 keys, sorted, which is what everything below wants.
                uk = np.unique(_pack(idx))

        with self._lock:
            self.scans += 1
            self.points_seen += n_kept
            # THE CUTS BITE HERE, before anything is counted as seen. A cut
            # region must not accumulate hits either, or lifting the cut would
            # republish a wall of voxels that the operator watched vanish and
            # never watched come back. Evaluated at voxel CENTRES, which is
            # the same geometry `_apply_cut` uses on what is already
            # published - see the note beside MAX_CUTS.
            if self._cuts and uk.size:
                uk = uk[~self._cut_mask(uk)]

            fresh = self._observe_locked(uk, sensor, near)
            self._reissue_locked()
            self._compact_locked()
        self.fold_ms = (time.perf_counter() - t_start) * 1e3
        return fresh

    def _observe_locked(self, uk: np.ndarray, sensor, near) -> int:
        """One scan's evidence, for and against. Caller holds the lock."""
        now = time.monotonic()
        keys = self._keys

        # -- which tracked voxels did this scan HIT
        if keys.size and uk.size:
            pos = np.searchsorted(keys, uk)
            known = (pos < keys.size) & (keys[np.minimum(pos, keys.size - 1)] == uk)
        else:
            pos = np.zeros(uk.shape, dtype=np.int64)
            known = np.zeros(uk.shape, dtype=bool)

        hit_idx = pos[known]
        is_hit = np.zeros(keys.size, dtype=bool)
        if hit_idx.size:
            is_hit[hit_idx] = True

        # -- which tracked voxels were LOOKED THROUGH with a clear line
        #
        # This is the carve test and it is the whole of the "in view is not
        # enough" argument. A voxel is contradicted only when a return in its
        # OWN angular bin came back NEARER than its own far corner. Anything
        # behind the nearest return is occluded and is left alone; anything in
        # a bin with no return at all was never looked at.
        clear = np.zeros(keys.size, dtype=bool)
        if near is not None and keys.size:
            sx, sy, sz = sensor
            c = self._cxyz
            dx, dy, dz = c[:, 0] - sx, c[:, 1] - sy, c[:, 2] - sz
            # THE RANGE GATE FIRST, and it is three multiplies rather than two
            # arctangents. A voxel outside [CARVE_MIN_M, max_range_m] can
            # never be judged clear anyway, so binning it is work with no
            # answer in it - and the tracking set is everything the robot has
            # ever seen, which grows with the building rather than with the
            # room it is standing in. This is what keeps the fold a function
            # of the local window instead of the whole drive.
            d2 = dx * dx + dy * dy + dz * dz
            sel = (d2 <= self.max_range_m ** 2) & (d2 >= CARVE_MIN_M ** 2)
            if sel.any():
                at = np.flatnonzero(sel)
                rng, b = self._bins(dx[at], dy[at], dz[at])
                stop = near[b]
                near_clear = np.isfinite(stop) & (rng < stop - self.carve_margin_m)
                clear[at[near_clear]] = True
            clear &= ~is_hit

        # -- apply it
        if is_hit.any():
            # Saturating, so a wall hit ten thousand times cannot wrap back
            # through the promotion threshold.
            self._hits[hit_idx] = np.minimum(
                self._hits[hit_idx].astype(np.int32) + 1, 65535).astype(np.uint16)
            self._score[hit_idx] = np.minimum(self._score[hit_idx] + 1.0,
                                              CARVE_MAX)
            self._seen[hit_idx] = now
        looked = is_hit | clear
        if looked.any():
            self._looks[looked] = np.minimum(
                self._looks[looked].astype(np.int64) + 1, 2 ** 32 - 1
            ).astype(np.uint32)
        if clear.any():
            self._score[clear] *= CARVE_DECAY

        # -- voxels seen for the FIRST time enter probation, never the wire
        if uk.size:
            nk = uk[~known] if keys.size else uk
            room = self.max_keys - keys.size
            if room <= 0:
                nk = nk[:0]
            elif nk.size > room:
                nk = nk[:room]
            if nk.size:
                self._insert_locked(nk, now)

        # -- retire what the room has contradicted into the ground
        gone = self._score < CARVE_FLOOR
        n_gone = int(gone.sum())
        if n_gone:
            self.carved += n_gone
            self._forget_locked(gone)

        # -- promote whatever has earned it
        return self._promote_locked()

    def _insert_locked(self, nk: np.ndarray, now: float) -> None:
        """Add newly seen keys to the tracking arrays, sorted."""
        npos = np.searchsorted(self._keys, nk)
        self._keys = np.insert(self._keys, npos, nk)
        self._cxyz = np.insert(self._cxyz, npos,
                               (_unpack(nk).astype(np.float64) + 0.5) * self.res,
                               axis=0)
        self._hits = np.insert(self._hits, npos,
                               np.ones(nk.size, dtype=np.uint16))
        self._looks = np.insert(self._looks, npos,
                                np.ones(nk.size, dtype=np.uint32))
        self._score = np.insert(self._score, npos,
                                np.ones(nk.size, dtype=np.float32))
        self._slot = np.insert(self._slot, npos,
                               np.full(nk.size, -1, dtype=np.int32))
        self._seen = np.insert(self._seen, npos, np.full(nk.size, now))
        self._rgb = np.insert(self._rgb, npos,
                              np.zeros((nk.size, 3), dtype=np.float32), axis=0)
        self._cn = np.insert(self._cn, npos, np.zeros(nk.size, dtype=np.uint16))

    def _forget_locked(self, mask: np.ndarray) -> None:
        """Drop tracked voxels, retiring any slots they hold."""
        slots = self._slot[mask]
        live = slots[slots >= 0]
        if live.size:
            self._retire_slots_locked(live)
        keep = ~mask
        self._keys = self._keys[keep]
        self._cxyz = self._cxyz[keep]
        self._hits = self._hits[keep]
        self._looks = self._looks[keep]
        self._score = self._score[keep]
        self._slot = self._slot[keep]
        self._seen = self._seen[keep]
        self._rgb = self._rgb[keep]
        self._cn = self._cn[keep]

    def _retire_slots_locked(self, slots: np.ndarray) -> None:
        """Mark slots dead and put them on the wire's retirement list."""
        slots = np.unique(np.asarray(slots, dtype=np.int64))
        slots = slots[(slots >= 0) & (slots < self._n)]
        slots = slots[self._slive[slots]]
        if slots.size == 0:
            return
        self._slive[slots] = False
        self._dirty[slots] = False
        self._skey[slots] = -1
        self._n_live -= int(slots.size)
        self._dead.extend(int(s) for s in slots)

    def _promote_locked(self) -> int:
        """Publish everything that has cleared probation. Returns how many.

        BOTH tests, and they catch different people. `min_hits` is the count
        and it is what a person walking straight through cannot reach;
        `promote_ratio` is the rate and it is what a person who keeps coming
        back cannot reach, because their looks climb while their hits do not.
        """
        if self._keys.size == 0:
            return 0
        ready = ((self._slot < 0) & (self._hits >= self.min_hits)
                 & (self._hits.astype(np.float64)
                    >= self.promote_ratio * np.maximum(self._looks, 1)))
        n = int(ready.sum())
        if n == 0:
            return 0
        room = self.max_voxels - self._n_live
        if room <= 0:
            self.dropped += n
            return 0
        idx = np.flatnonzero(ready)
        if n > room:
            self.dropped += n - room
            idx = idx[:room]
            n = room
        base = self._n
        self._grow_slots_locked(base + n)
        # From the KEY, which is the index. Dividing the cached centre back
        # down would be the same number until it was not, and a half-voxel
        # slip draws the whole room 2 cm south-west looking entirely correct.
        self._svox[base:base + n] = _unpack(self._keys[idx])
        self._srgb[base:base + n] = np.clip(self._rgb[idx] + 0.5,
                                            0, 255).astype(np.uint8)
        self._sconf[base:base + n] = _conf_byte(self._cn[idx])
        self._slive[base:base + n] = True
        self._skey[base:base + n] = self._keys[idx]
        self._dirty[base:base + n] = False
        self._slot[idx] = np.arange(base, base + n, dtype=np.int32)
        self._n = base + n
        self._n_live += n
        return n

    def _grow_slots_locked(self, need: int) -> None:
        cap = self._svox.shape[0]
        if need <= cap:
            return
        while cap < need:
            cap *= 2
        def _grow(a, fill=0):
            shape = (cap,) + a.shape[1:]
            out = np.full(shape, fill, dtype=a.dtype)
            out[:self._n] = a[:self._n]
            return out
        self._svox = _grow(self._svox)
        self._srgb = _grow(self._srgb)
        self._sconf = _grow(self._sconf)
        self._slive = _grow(self._slive, False)
        self._skey = _grow(self._skey, -1)
        self._dirty = _grow(self._dirty, False)

    def _reissue_locked(self) -> int:
        """Re-publish slots whose colour changed after they were sent.

        The wire has an ADD stream and a DEAD list and NO MODIFY, so the only
        way a colour reaches a client that already holds the voxel is to
        retire the slot and append it again. Bounded per scan, because a
        camera sweep can dirty a whole room at once and an unbounded rebuild
        would land the entire map on the wire in one frame.
        """
        if self._n == 0 or self._keys.size == 0:
            return 0
        dirty = np.flatnonzero(self._dirty[:self._n] & self._slive[:self._n])
        if dirty.size == 0:
            return 0
        if dirty.size > REISSUE_PER_SCAN:
            dirty = dirty[:REISSUE_PER_SCAN]
        keys = self._skey[dirty]
        pos = np.searchsorted(self._keys, keys)
        ok = (pos < self._keys.size) & (self._keys[np.minimum(
            pos, max(self._keys.size - 1, 0))] == keys)
        self._retire_slots_locked(dirty)
        idx = pos[ok]
        if idx.size == 0:
            return 0
        self._slot[idx] = -1
        # Straight back onto the end of the array with the colour attached.
        n = idx.size
        room = self.max_voxels - self._n_live
        if room < n:
            n = max(0, room)
            idx = idx[:n]
        if n == 0:
            return 0
        base = self._n
        self._grow_slots_locked(base + n)
        self._svox[base:base + n] = _unpack(self._keys[idx])
        self._srgb[base:base + n] = np.clip(self._rgb[idx] + 0.5, 0, 255).astype(np.uint8)
        self._sconf[base:base + n] = _conf_byte(self._cn[idx])
        self._slive[base:base + n] = True
        self._skey[base:base + n] = self._keys[idx]
        self._dirty[base:base + n] = False
        self._slot[idx] = np.arange(base, base + n, dtype=np.int32)
        self._n = base + n
        self._n_live += n
        return n

    def _compact_locked(self) -> bool:
        """Rebuild the slot array when a quarter of it is dead, and BUMP THE
        EPOCH so every client resends from scratch.

        Straight out of the contract, and the fraction is why it is 25% and
        not 5%: a full 400k resend at MAX_PER_FRAME and MAP_HZ 2.0 takes about
        8.5 s, so this has to be rare rather than tidy.
        """
        n_dead = len(self._dead)
        if self._n == 0 or n_dead < DEAD_COMPACT_FRAC * self._n:
            return False
        # The absolute floor, and it only binds on a map big enough for the
        # resend to be visible. See DEAD_COMPACT_MIN.
        if n_dead < DEAD_COMPACT_MIN and self._n_live > CHEAP_RESEND_VOXELS:
            return False
        n_old = self._n
        live = np.flatnonzero(self._slive[:self._n])
        k = live.size
        cap = max(4096, 1 << max(12, int(k - 1).bit_length() + 1)) if k else 4096
        svox = np.zeros((cap, 3), dtype=np.int32)
        srgb = np.zeros((cap, 3), dtype=np.uint8)
        sconf = np.zeros(cap, dtype=np.uint8)
        slive = np.zeros(cap, dtype=bool)
        skey = np.full(cap, -1, dtype=np.int64)
        if k:
            svox[:k] = self._svox[live]
            srgb[:k] = self._srgb[live]
            sconf[:k] = self._sconf[live]
            slive[:k] = True
            skey[:k] = self._skey[live]
        self._svox, self._srgb, self._sconf = svox, srgb, sconf
        self._slive, self._skey = slive, skey
        self._dirty = np.zeros(cap, dtype=bool)
        self._n = int(k)
        self._n_live = int(k)
        self._dead = []
        # Remap every tracked voxel that held a slot. A table indexed by the
        # OLD slot, not a key lookup: the slot IS the identity here, and a
        # rebuilt array that renumbered by key would silently reorder the
        # publish stream, which is the one thing the protocol forbids.
        if self._slot.size:
            old_to_new = np.full(n_old, -1, dtype=np.int32)
            if k:
                old_to_new[live] = np.arange(k, dtype=np.int32)
            held = self._slot >= 0
            if held.any():
                self._slot[held] = old_to_new[self._slot[held]]
        self.epoch += 1
        return True

    # -- colour --------------------------------------------------------------

    def colour(self, points: np.ndarray, rgb: np.ndarray) -> int:
        """Fuse camera colour onto voxels that ALREADY EXIST. Returns how many.

        `points` is (N, 3) odom-frame XYZ - the camera's own estimate of where
        each colour sample landed - and `rgb` is (N, 3) uint8. A sample that
        falls on a voxel this map has never seen is DISCARDED, because colour
        must never create geometry: a camera that is wrong about where it is
        pointing has to produce a wrongly coloured room, never an invented
        one. That is the same boundary the header draws for everything else
        here.

        The accumulator is a running mean with a sample count, exactly as
        REALSENSE_PLAN 3.2 specifies, so one bad glance cannot overwrite a
        well-seen voxel. The count saturates into the wire's confidence byte:
        `a` in vox16c is 0 for a voxel the camera has never seen, and the
        renderer falls back to the height ramp for those rather than drawing
        them black.

        There is no camera yet (REALSENSE_PLAN 18.5 puts the colour cloud
        first in the build order). This is the API it will call and it is
        tested with synthetic colour.
        """
        if self.locked:
            return 0
        p = np.asarray(points, dtype=np.float64)
        c = np.asarray(rgb)
        if p.ndim != 2 or p.shape[1] != 3 or p.shape[0] == 0:
            return 0
        if c.ndim != 2 or c.shape[1] != 3 or c.shape[0] != p.shape[0]:
            raise ValueError("rgb must be (N, 3) alongside (N, 3) points")
        c = np.clip(np.asarray(c, dtype=np.float32), 0.0, 255.0)
        idx = np.floor(p * (1.0 / self.res)).astype(np.int64)
        ok = np.all((idx > _I16_MIN) & (idx <= _I16_MAX), axis=1)
        if not ok.all():
            idx, c = idx[ok], c[ok]
        if idx.shape[0] == 0:
            return 0
        keys = _pack(idx)
        # Several samples can land in one voxel in one frame. Average them
        # first, then apply ONE weighted update, or the last sample would be
        # weighted more heavily than the first for no reason.
        uk, inv = np.unique(keys, return_inverse=True)
        cnt = np.bincount(inv, minlength=uk.size).astype(np.float32)
        mean = np.empty((uk.size, 3), dtype=np.float32)
        for ch in range(3):
            mean[:, ch] = np.bincount(inv, weights=c[:, ch],
                                      minlength=uk.size).astype(np.float32)
        mean /= cnt[:, None]

        with self._lock:
            if self._keys.size == 0:
                return 0
            pos = np.searchsorted(self._keys, uk)
            known = (pos < self._keys.size) & (
                self._keys[np.minimum(pos, self._keys.size - 1)] == uk)
            if not known.any():
                return 0
            tp = pos[known]
            k = cnt[known]
            old_n = self._cn[tp].astype(np.float32)
            new_n = old_n + k
            self._rgb[tp] += (mean[known] - self._rgb[tp]) * (k / new_n)[:, None]
            self._cn[tp] = np.minimum(new_n, 65535).astype(np.uint16)
            self.coloured += int(k.sum())
            # A voxel already on the wire has to be RE-ISSUED to carry its new
            # colour; one still in probation will simply be published with it.
            #
            # BUT ONLY IF THE BYTES WOULD ACTUALLY CHANGE, and that condition
            # is the whole difference between a console that fills in and one
            # that resets. A reissue RETIRES a slot and appends a new one, so
            # every re-coloured voxel adds to `_dead`; at DEAD_COMPACT_FRAC
            # the map compacts and BUMPS THE EPOCH, and every browser
            # redownloads the room from scratch.
            #
            # Marking every touched voxel dirty every frame means a wall that
            # has been the same colour for a minute churns forever. Measured
            # on a 114k-voxel room coloured at 5 Hz: an epoch bump every 3.8 s,
            # each costing 2.4 s of resend at MAX_PER_FRAME and MAP_HZ - so the
            # console spent 63% of its life refilling and looked, correctly,
            # like it was scanning the room over and over.
            #
            # The test is EXACT rather than a tolerance: compute the bytes
            # `_reissue_locked` would write and compare them with the bytes
            # already sent. If they are identical, sending them again is
            # provably pointless. It also self-limits, which is what makes it
            # safe: a region being learned churns while its running mean and
            # its sample count are still moving, and goes quiet the moment
            # both have settled - `_sconf` saturates at 255, so it stops
            # changing rather than creeping forever.
            slots = self._slot[tp]
            held = slots >= 0
            live = np.zeros(0, dtype=np.int32)
            if held.any():
                sl, tpl = slots[held], tp[held]
                # The SAME expressions _reissue_locked uses, or the comparison
                # would be against a value that is never actually sent.
                want_rgb = np.clip(self._rgb[tpl] + 0.5, 0,
                                   255).astype(np.uint8)
                want_conf = _conf_byte(self._cn[tpl])
                moved = (np.any(self._srgb[sl] != want_rgb, axis=1)
                         | (self._sconf[sl] != want_conf))
                live = sl[moved]
            if live.size:
                self._dirty[live] = True
                # Straight away, bounded, on the CAMERA's thread. Waiting for
                # the next LiDAR scan would work on a driving robot and would
                # leave a parked one - which is exactly when a colour sweep
                # happens (REALSENSE_PLAN 3.4: parked frames are the ones with
                # trustworthy extrinsics) - holding a colour it never sends.
                self._reissue_locked()
                self._compact_locked()
            return int(tp.size)

    # -- clearing ------------------------------------------------------------

    def clear(self) -> None:
        """Forget everything and invalidate every client's cursor."""
        with self._mail_lock:
            self._mail = None
        with self._lock:
            self.epoch += 1
            self._svox = np.zeros((4096, 3), dtype=np.int32)
            self._srgb = np.zeros((4096, 3), dtype=np.uint8)
            self._sconf = np.zeros(4096, dtype=np.uint8)
            self._slive = np.zeros(4096, dtype=bool)
            self._skey = np.zeros(4096, dtype=np.int64)
            self._dirty = np.zeros(4096, dtype=bool)
            self._n = 0
            self._n_live = 0
            self._dead = []
            self._keys = np.zeros(0, dtype=np.int64)
            self._cxyz = np.zeros((0, 3), dtype=np.float64)
            self._hits = np.zeros(0, dtype=np.uint16)
            self._looks = np.zeros(0, dtype=np.uint32)
            self._score = np.zeros(0, dtype=np.float32)
            self._slot = np.zeros(0, dtype=np.int32)
            self._seen = np.zeros(0, dtype=np.float64)
            self._rgb = np.zeros((0, 3), dtype=np.float32)
            self._cn = np.zeros(0, dtype=np.uint16)
            self.dropped = 0
            self.carved = 0
            self.scans = 0
            self.scans_dropped = 0
            self.points_seen = 0
            self.coloured = 0

    # -- cuts ----------------------------------------------------------------
    #
    # `clear()` above deliberately does NOT drop the cuts. An operator who
    # cropped the open doorway away wants it cropped in the next room build
    # too; `clear_cuts()` is the separate button for changing their mind.

    def _key_centres(self, keys: np.ndarray) -> np.ndarray:
        return (_unpack(keys).astype(np.float64) + 0.5) * self.res

    def _live_slots(self) -> np.ndarray:
        """Caller holds the lock."""
        return np.flatnonzero(self._slive[:self._n])

    def _vox_centres(self) -> np.ndarray:
        """Caller holds the lock. LIVE published voxels only, in metres."""
        live = self._live_slots()
        return (self._svox[live].astype(np.float64) + 0.5) * self.res

    def _cut_mask(self, keys: np.ndarray) -> np.ndarray:
        """(n,) bool: packed keys falling inside ANY active cut."""
        if not self._cuts or keys.size == 0:
            return np.zeros(keys.shape, dtype=bool)
        c = self._key_centres(keys)
        out = np.zeros(keys.shape, dtype=bool)
        for cut in self._cuts:
            out |= _inside(cut["planes"], c)
        return out

    def _box_of(self, pts: np.ndarray):
        """The metre box spanning some voxel centres, grown to their corners."""
        if pts.shape[0] == 0:
            return None
        h = 0.5 * self.res
        lo, hi = pts.min(axis=0) - h, pts.max(axis=0) + h
        return [float(lo[0]), float(lo[1]), float(lo[2]),
                float(hi[0]), float(hi[1]), float(hi[2])]

    def _cuts_json_locked(self):
        return [{"removed": int(c["removed"]), "box": c["box"],
                 "planes": [[float(v) for v in row] for row in c["planes"]]}
                for c in self._cuts]

    def cuts(self):
        with self._lock:
            return self._cuts_json_locked()

    def cut(self, planes: Any, *, preview: bool = False) -> Dict[str, Any]:
        """Delete a convex region, and keep deleting it as new scans arrive.

        `planes` is a list of [a, b, c, d]; a voxel is inside when every one
        of them satisfies `a*x + b*y + c*z + d <= 0`. Raises ValueError on
        anything malformed - see `parse_planes` for why refusing loudly
        matters more here than in most places.

        `preview=True` counts and measures without changing anything, which is
        what the console asks for first: a frustum dragged at the wrong angle
        can span the whole room, and a number in front of the operator is the
        only guard against that which does not depend on them being careful.

        THE EPOCH IS BUMPED ON EVERY COMMITTED CHANGE, even one that removed
        no voxels. It costs a full re-send of the cloud, which is a couple of
        seconds of refill at MAP_HZ, and it buys the guarantee that every
        connected console - not just the one that pressed the button - is
        holding the current cut list. Operator actions are rare and manual;
        the consistency is worth more than the bandwidth.
        """
        pl = parse_planes(planes)
        with self._lock:
            if not preview and len(self._cuts) >= MAX_CUTS:
                raise ValueError(f"already at the {MAX_CUTS}-cut limit; "
                                 "undo or clear one first")
            centres = self._vox_centres()
            kill = _inside(pl, centres)
            n = int(kill.sum())
            box = self._box_of(centres[kill])
            if preview:
                return {"preview": True, "removed": n, "total": int(self._n_live),
                        "box": box, "cuts": self._cuts_json_locked()}
            self._cuts.append({"planes": pl, "removed": n, "box": box})
            self._drop_locked(pl)
            self.cut_removed += n
            self.epoch += 1
            return {"preview": False, "removed": n, "total": int(self._n_live),
                    "box": box, "cuts": self._cuts_json_locked()}

    def _drop_locked(self, planes: np.ndarray) -> None:
        """Remove every tracked voxel inside `planes`, published or not.

        The keys go too, so that lifting the cut later lets the region fill in
        from scratch rather than being permanently held down by hit counts
        that are already past the promotion threshold and can therefore never
        promote again. That failure would present as a cut that cannot be
        undone, with nothing in the code saying so.
        """
        if self._keys.size:
            kk = _inside(planes, self._cxyz)
            if kk.any():
                self._forget_locked(kk)
        # Anything published whose tracking entry has already gone - there is
        # none by construction, but a slot that outlived its key would be a
        # voxel nothing could ever delete, so it is swept here too.
        live = self._live_slots()
        if live.size:
            centres = (self._svox[live].astype(np.float64) + 0.5) * self.res
            kill = _inside(planes, centres)
            if kill.any():
                self._retire_slots_locked(live[kill])

    def undo_cut(self) -> Dict[str, Any]:
        """Lift the most recent cut.

        IT DOES NOT PUT THE POINTS BACK - nothing here could, they were
        deleted. What it does is stop the region being filtered, so the LiDAR
        refills it if and when it looks there again. The console says exactly
        that, because an "undo" that quietly means something weaker is worse
        than no undo at all.
        """
        with self._lock:
            if not self._cuts:
                raise ValueError("there are no cuts to undo")
            gone = self._cuts.pop()
            self.epoch += 1
            return {"lifted": 1, "removed_was": int(gone["removed"]),
                    "total": int(self._n_live), "cuts": self._cuts_json_locked()}

    def clear_cuts(self) -> Dict[str, Any]:
        """Lift every cut. Same caveat as `undo_cut`: nothing comes back."""
        with self._lock:
            n = len(self._cuts)
            if n == 0:
                raise ValueError("there are no cuts to clear")
            self._cuts = []
            self.epoch += 1
            return {"lifted": n, "total": int(self._n_live), "cuts": []}

    # -- the web server's half ----------------------------------------------

    @property
    def count(self) -> int:
        """Published voxels a client would draw. Dead slots are not voxels."""
        return self._n_live

    @property
    def slots(self) -> int:
        return self._n

    def rev(self, n_sent: Optional[int] = None) -> int:
        """The ADD-cursor value for `n_sent` slots of the CURRENT epoch."""
        n = self._n if n_sent is None else int(n_sent)
        return self.epoch * EPOCH_STRIDE + n

    def delta(self, cursor: Any = 0,
              max_points: int = MAX_PER_FRAME,
              encoding: str = "vox16c"
              ) -> Optional[Tuple[Any, Dict[str, Any], bytes]]:
        """(cursor, header, payload) of what this cursor has not seen, or None.

        `cursor` is a previous cursor from this same method - which is exactly
        what webserver.py remembers per client and hands back. It is OPAQUE to
        the server: it carries the ADD position and how many retirements this
        client has been told about, because the two advance independently and
        deduplicating on the ADD half alone would deliver no deletion ever.

        A cursor from a different epoch is not "wrong", it is stale, and the
        answer to it is the whole map plus `reset: true` - which is also what
        a client gets after a compaction, and is why compaction is allowed to
        renumber slots at all.

        `encoding` is "vox16c" - xyz then rgba, 10 bytes a voxel. "vox16" is
        still offered for an old client: xyz only, 6 bytes, no colour and no
        retirements, which degrades to grey points rather than a broken page.
        """
        with self._lock:
            epoch, total = self.epoch, self._n
            c_rev, dead_sent = parse_cursor(cursor)
            c_epoch, base = divmod(int(c_rev), EPOCH_STRIDE)
            n_dead = len(self._dead)
            reset = (c_epoch != epoch) or (base > total) or (dead_sent > n_dead)
            if reset:
                base, dead_sent = 0, 0
            n = min(int(max_points), total - base)
            legacy = (encoding == "vox16")
            dead: List[int] = []
            if not legacy and dead_sent < n_dead:
                dead = self._dead[dead_sent:dead_sent + MAX_DEAD_PER_FRAME]
            if n == 0 and not dead and not reset:
                return None
            sl = slice(base, base + n)
            xyz = self._svox[sl].astype("<i2")
            if n:
                # A slot can die before every client has been sent it, and the
                # client indexes its array by slot, so the row cannot be
                # skipped. It is written as the sentinel AND named in `dead`.
                gone = ~self._slive[sl]
                if gone.any():
                    xyz[gone] = _DEAD_XYZ
            payload = xyz.tobytes()
            if not legacy:
                rgba = np.zeros((n, 4), dtype=np.uint8)
                if n:
                    rgba[:, :3] = self._srgb[sl]
                    rgba[:, 3] = self._sconf[sl]
                payload += rgba.tobytes()
            header = {
                "layer": self.layer,
                # SOURCE, not STATE. `state` is whether this map is still
                # folding scans; `source` is whether it is the robot's live
                # map or one built offline and imported, and a locked live map
                # is still the live layer.
                "source": self.source,
                "built_at": self.built_at,
                "state": self.state,
                "encoding": "vox16" if legacy else "vox16c",
                "res": self.res,
                "base": int(base),
                "count": int(n),
                "total": int(total),
                "epoch": int(epoch),
                "reset": bool(reset),
                "rev": int(epoch * EPOCH_STRIDE + base + n),
                "dead": [int(s) for s in dead],
                "live": int(self._n_live),
                "dropped": int(self.dropped),
                "full": bool(self._n_live >= self.max_voxels),
                # The cut list rides every cloud frame, not just the ack of
                # the console that made the cut. A second console showing an
                # uncropped room that the robot is actively cropping would be
                # a view that looks authoritative and is not.
                "cuts": self._cuts_json_locked(),
            }
            nxt = (header["rev"], dead_sent + len(dead))
            return nxt, header, payload

    def stats(self, block: bool = True) -> Dict[str, Any]:
        """The map's counters. `block=False` NEVER WAITS for the worker.

        THE CONTROL THREAD MUST CALL IT WITH block=False. The worker holds
        `_lock` for most of every fold, and a fold costs 74-152 ms on the
        robot once the room is mapped, so a blocking read from the 10 Hz
        state publish waited out whatever was left of it. Measured on
        drive_v3_2026-10-13_18-24-02: the publish stage p95 90.6 ms in AUTO,
        and per 1 s window its cost tracked the worker's busy time (corr
        +0.79). On the bench a blocking read waited p95 40.5 ms at a 61 ms
        fold and a non-blocking one 0.1 ms (CLAUDE.md 39.1).

        With block=False and the lock busy this returns the LAST answer, at
        most one fold old, with `scans_dropped` fresh (it lives under the
        mail lock, which is only ever held for a pointer swap) and
        `stale: True` so a reader can tell. Every fresh answer refreshes
        that copy, whichever way it was asked for.
        """
        # `scans_dropped` lives under `_mail_lock` and everything else under
        # `_lock`, so it is read FIRST and the two locks are never held at the
        # same time. Nothing in this class takes them in the other order
        # today, so a cycle is impossible either way - but "impossible today"
        # is how lock inversions get introduced by the next edit, and holding
        # one lock is cheaper to keep true than remembering an ordering rule.
        with self._mail_lock:
            dropped_scans = int(self.scans_dropped)
        if not self._lock.acquire(blocking=bool(block)):
            out = dict(self._stats_cache)
            out["scans_dropped"] = dropped_scans
            out["stale"] = True
            return out
        try:
            out = self._stats_locked(dropped_scans)
            self._stats_cache = out
        finally:
            self._lock.release()
        return dict(out, stale=False)

    def _stats_locked(self, dropped_scans: int) -> Dict[str, Any]:
        return {"voxels": self._n_live, "slots": self._n,
                "dead": len(self._dead),
                "tracked": int(self._keys.size),
                "dropped": self.dropped, "carved": self.carved,
                "scans": self.scans,
                "cuts": len(self._cuts), "cut_removed": self.cut_removed,
                "scans_dropped": dropped_scans,
                "points": self.points_seen, "res": self.res,
                "epoch": self.epoch, "state": self.state,
                "source": self.source, "layer": self.layer,
                "built_at": self.built_at,
                "coloured": self.coloured,
                "fold_ms": round(self.fold_ms, 3),
                "full": self._n_live >= self.max_voxels}

    def bounds(self) -> Optional[Tuple[float, float, float, float, float, float]]:
        """(x0, y0, z0, x1, y1, z1) in metres, or None while empty."""
        with self._lock:
            live = self._live_slots()
            if live.size == 0:
                return None
            v = self._svox[live]
            lo = v.min(axis=0).astype(np.float64) * self.res
            hi = (v.max(axis=0).astype(np.float64) + 1.0) * self.res
        return (float(lo[0]), float(lo[1]), float(lo[2]),
                float(hi[0]), float(hi[1]), float(hi[2]))

    # -- the saved artifact --------------------------------------------------

    def save(self, path: str, meta: Optional[Dict[str, Any]] = None) -> str:
        """Write the map to an .npz. What comes back is the same picture.

        Colour, hit counts and carve scores all travel, so a map that is
        loaded and set back to LIVE carries on from where it stopped rather
        than re-serving its whole probation.
        """
        with self._lock:
            planes = ([c["planes"] for c in self._cuts] or
                      [np.zeros((0, 4), dtype=np.float64)])
            live = self._live_slots()
            blob = {
                "version": np.int64(SAVE_VERSION),
                "res": np.float64(self.res),
                "z_min": np.float64(self.z_min), "z_max": np.float64(self.z_max),
                "max_range_m": np.float64(self.max_range_m),
                "min_hits": np.int64(self.min_hits),
                "promote_ratio": np.float64(self.promote_ratio),
                "max_voxels": np.int64(self.max_voxels),
                "keys": self._keys, "hits": self._hits, "looks": self._looks,
                "score": self._score, "seen": self._seen,
                "rgb": self._rgb, "cn": self._cn, "slot": self._slot,
                "svox": self._svox[:self._n], "srgb": self._srgb[:self._n],
                "sconf": self._sconf[:self._n], "slive": self._slive[:self._n],
                "skey": self._skey[:self._n],
                "dead": np.asarray(self._dead, dtype=np.int64),
                "n_live": np.int64(self._n_live),
                "source": np.asarray(self.source),
                "built_at": np.float64(time.time() if self.built_at is None
                                       else self.built_at),
                "cut_planes": np.concatenate(planes, axis=0),
                "cut_lens": np.asarray([c["planes"].shape[0]
                                        for c in self._cuts], dtype=np.int64),
                "meta": np.asarray(json.dumps(dict(meta or {},
                                                   saved=time.time(),
                                                   voxels=int(self._n_live)))),
            }
        d = os.path.dirname(os.path.abspath(path))
        if d:
            os.makedirs(d, exist_ok=True)
        np.savez_compressed(path, **blob)
        return path

    def load(self, path: str, source: Optional[str] = None) -> Dict[str, Any]:
        """Replace this map with a saved one and LOCK it.

        Locked on purpose: a loaded map is an artifact, and the first thing a
        live scan would do to it is start carving it against a room the robot
        may not even be standing in. `set_state("live")` is the deliberate
        second step.

        The epoch is bumped, so every connected console throws its copy away
        rather than splicing the loaded room onto the one it was drawing.
        """
        with np.load(path, allow_pickle=False) as z:
            ver = int(z["version"])
            if ver != SAVE_VERSION:
                raise ValueError(f"cloud file version {ver}, expected "
                                 f"{SAVE_VERSION}")
            res = float(z["res"])
            keys = z["keys"].astype(np.int64)
            n = int(z["svox"].shape[0])
            cap = max(4096, 1 << max(12, int(max(n - 1, 0)).bit_length() + 1))
            def _pad(a, fill=0):
                out = np.full((cap,) + a.shape[1:], fill, dtype=a.dtype)
                out[:n] = a
                return out
            with self._mail_lock:
                self._mail = None
            with self._lock:
                self.res = res
                self.z_min, self.z_max = float(z["z_min"]), float(z["z_max"])
                self.max_range_m = float(z["max_range_m"])
                self.min_hits = int(z["min_hits"])
                self.promote_ratio = float(z["promote_ratio"])
                self.max_voxels = int(z["max_voxels"])
                self.carve_margin_m = (0.5 * math.sqrt(3.0) * self.res
                                       + CARVE_MARGIN_SIGMA * RANGE_NOISE_M)
                self._keys = keys
                self._cxyz = ((_unpack(keys).astype(np.float64) + 0.5) * res
                              if keys.size else np.zeros((0, 3), np.float64))
                self._hits = z["hits"].astype(np.uint16)
                self._looks = z["looks"].astype(np.uint32)
                self._score = z["score"].astype(np.float32)
                self._seen = z["seen"].astype(np.float64)
                self._rgb = z["rgb"].astype(np.float32)
                self._cn = z["cn"].astype(np.uint16)
                self._slot = z["slot"].astype(np.int32)
                self._svox = _pad(z["svox"].astype(np.int32))
                self._srgb = _pad(z["srgb"].astype(np.uint8))
                self._sconf = _pad(z["sconf"].astype(np.uint8))
                self._slive = _pad(z["slive"].astype(bool), False)
                self._skey = _pad(z["skey"].astype(np.int64), -1)
                self._dirty = np.zeros(cap, dtype=bool)
                self._n = n
                self._n_live = int(z["n_live"])
                self._dead = [int(s) for s in z["dead"]]
                cuts, at = [], 0
                pl_all = z["cut_planes"].astype(np.float64)
                for ln in z["cut_lens"].astype(np.int64):
                    pl = pl_all[at:at + int(ln)]
                    at += int(ln)
                    cuts.append({"planes": pl, "removed": 0, "box": None})
                self._cuts = cuts
                self.epoch += 1
                self.state = STATE_LOCKED
                # A FILE IS AN IMPORT. Whatever the map was when it was
                # written, reading one back is the offline-built case by
                # default, and the recorded source is deliberately not
                # consulted: a snapshot of the live layer saved this morning
                # is not the robot's live map this afternoon, and labelling it
                # as one would put a stale room on the console under the name
                # of the current one. The caller can still say otherwise -
                # reloading a snapshot as live is a real thing to want - but
                # it has to say so out loud.
                src = SOURCE_BUILT if source is None else source
                if src not in SOURCES:
                    raise ValueError(f"source must be one of {SOURCES}")
                self.source = src
                self.built_at = (float(z["built_at"]) if "built_at" in z.files
                                 else time.time())
                meta = json.loads(str(z["meta"]))
        return {"path": path, "voxels": self._n_live, "state": self.state,
                "source": self.source, "layer": self.layer,
                "built_at": self.built_at, "meta": meta}

    @classmethod
    def from_file(cls, path: str, source: Optional[str] = None) -> "CloudMap":
        """A CloudMap built from a saved artifact, LOCKED and BUILT."""
        with np.load(path, allow_pickle=False) as z:
            cm = cls(res=float(z["res"]))
        cm.load(path, source=source)
        return cm

    # -- the other direction, for tests and for offline replay ---------------

    def points(self) -> np.ndarray:
        """(n, 3) float64 voxel CENTRES in metres. Not on any hot path."""
        with self._lock:
            live = self._live_slots()
            v = self._svox[live].astype(np.float64)
        return (v + 0.5) * self.res

    def colours(self) -> Tuple[np.ndarray, np.ndarray]:
        """((n, 3) uint8 RGB, (n,) uint8 confidence) beside `points()`."""
        with self._lock:
            live = self._live_slots()
            return self._srgb[live].copy(), self._sconf[live].copy()

    def voxel_state(self, xyz) -> Optional[Dict[str, Any]]:
        """Everything known about the voxel containing a point, or None.

        For tests and for reading a live map by hand. Not on any hot path.
        """
        idx = np.floor(np.asarray(xyz, dtype=np.float64)
                       * (1.0 / self.res)).astype(np.int64)
        key = int(_pack(idx.reshape(1, 3))[0])
        with self._lock:
            pos = int(np.searchsorted(self._keys, key))
            if pos >= self._keys.size or int(self._keys[pos]) != key:
                return None
            return {"hits": int(self._hits[pos]), "looks": int(self._looks[pos]),
                    "score": float(self._score[pos]),
                    "slot": int(self._slot[pos]),
                    "published": bool(self._slot[pos] >= 0),
                    "rgb": tuple(int(v) for v in np.round(self._rgb[pos])),
                    "colour_n": int(self._cn[pos])}


def _pack(idx: np.ndarray) -> np.ndarray:
    """(n, 3) int64 voxel indices -> (n,) int64 keys."""
    return (((idx[:, 0] + _KEY_OFF) << (2 * _KEY_BITS))
            | ((idx[:, 1] + _KEY_OFF) << _KEY_BITS)
            | (idx[:, 2] + _KEY_OFF))


def _unpack(keys: np.ndarray) -> np.ndarray:
    """(n,) int64 keys -> (n, 3) int32 voxel indices. The inverse of _pack."""
    mask = (1 << _KEY_BITS) - 1
    out = np.empty((keys.size, 3), dtype=np.int32)
    out[:, 0] = ((keys >> (2 * _KEY_BITS)) & mask) - _KEY_OFF
    out[:, 1] = ((keys >> _KEY_BITS) & mask) - _KEY_OFF
    out[:, 2] = (keys & mask) - _KEY_OFF
    return out


def decode_vox16(header: Dict[str, Any], payload: bytes) -> np.ndarray:
    """The wire format read back: (n, 3) float64 voxel centres, in metres.

    Reads the xyz block, which is the FIRST count*6 bytes of either encoding.
    That is the whole reason the contract puts colour after the geometry
    rather than interleaving it: an Int16Array view at offset 0 stays valid
    and the old decoder path is unchanged.

    The browser has its own copy of this in web/app.js and the two are checked
    against each other by tests/test_frontend.py, for the same reason the RLE
    decoder is: two implementations of one binary format in two languages is
    the pairing that silently draws a plausible room that is not the room.
    """
    n = int(header["count"])
    res = float(header["res"])
    if n == 0:
        return np.zeros((0, 3), dtype=np.float64)
    want = n * 6
    if len(payload) < want:
        raise ValueError(f"vox16 payload is {len(payload)} bytes, need {want}")
    idx = np.frombuffer(payload[:want], dtype="<i2").reshape(n, 3)
    return (idx.astype(np.float64) + 0.5) * res


def decode_vox16c(header: Dict[str, Any], payload: bytes):
    """vox16c read back: ((n, 3) centres in metres, (n, 4) uint8 rgba).

    `a` is COLOUR CONFIDENCE, not opacity: 0 means the camera has never seen
    this voxel and the renderer must fall back to the height ramp. Drawing a
    zero-confidence voxel with its stored RGB would paint every uncoloured
    point black, which reads as a hole in the room.
    """
    xyz = decode_vox16(header, payload)
    n = int(header["count"])
    if n == 0:
        return xyz, np.zeros((0, 4), dtype=np.uint8)
    want = n * 6 + n * 4
    if len(payload) < want:
        raise ValueError(f"vox16c payload is {len(payload)} bytes, need {want}")
    rgba = np.frombuffer(payload[n * 6:want], dtype=np.uint8).reshape(n, 4)
    return xyz, rgba


__all__ = ["CloudMap", "decode_vox16", "decode_vox16c", "parse_planes",
           "parse_cursor", "VOXEL_M", "Z_MIN_M", "Z_MAX_M", "MIN_HITS",
           "PROMOTE_HITS", "PROMOTE_RATIO", "PERSON_SCANS",
           "PROMOTE_LATENCY_S", "THIN_HIT_PROB", "CARVE_DECAY", "CARVE_MAX",
           "CARVE_FLOOR", "CARVE_MIN_M", "CARVE_BIN_DEG",
           "CARVE_FILL_DEG", "SCAN_HZ",
           "MAX_VOXELS", "MAX_PER_FRAME", "MAX_DEAD_PER_FRAME",
           "DEAD_COMPACT_FRAC", "REISSUE_PER_SCAN", "EPOCH_STRIDE",
           "MAX_RANGE_M", "MAX_CUTS", "MAX_PLANES", "STATE_LIVE",
           "STATE_LOCKED", "STATES", "SOURCE_LIVE", "SOURCE_BUILT",
           "SOURCES", "LAYER_LIVE", "LAYER_BUILT", "SAVE_VERSION"]
