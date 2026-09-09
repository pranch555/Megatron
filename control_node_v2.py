"""control_node_v2.py - 50 Hz control node for the ONE-network v2 policy.

    LiDAR cloud -> OccupancyGridV2 -> 32 rays + 32 validity (~10 Hz) --.
    FAST-LIO2 odom -> pose, v, w -------------------------------------->|
    goal --> wavefront distance field --> two waypoints (10 Hz) ------>  TankPolicyV2
                                                                          |
                                                                    SafetyLayer
                                                                          |
                                                                    MotorBridge

Differences from `control_node.py`, which drives the superseded two-network
stack and is left untouched so the old configuration still runs:

  32 rays, not 16          the policy is trained on 11.25 deg spacing
  validity flags           "never looked" is no longer indistinguishable from
                           "clear to 3 m"
  a planner in the loop    the policy chases two lookahead waypoints off a
                           wavefront field, not a raw goal bearing
  frame stack              idx 80..111 carry the previous ray refresh
  one network              the Task A driver is gone; the board's own speed
                           loop tracks to 1%

SAFETY ARC. `safety.FORWARD_ARC` is (0, 1, 2, 14, 15), which is a +/-45 deg
fan on a SIXTEEN ray layout. Handed 32 rays those same indices would include
two rays pointing almost directly BACKWARD, so the forward hard-stop would be
watching the wrong directions. V2_FORWARD_ARC below is the 32-ray equivalent.

TIME DILATION IS OFF FOR V2 (--time-scale defaults to 1.0, changed
2026-08-18). The 1.52 dilation belonged to the OLD 0.5 m/s policy; v2's
V_MAX 0.31 was chosen so the whole action box is executable (RETRAIN_PLAN
G.5.9), so there is no saturation and nothing to dilate. Worse, this file
applied k INVERTED relative to control_node.py (HANDOFF 0.3 defect 1), which
below saturation made per-step displacement 2.31x what training used. At
k = 1.0 both halves of that inversion are the identity, so the defect is
inert. The flag stays for experiments only.

STARTUP PIVOT SCAN (RETRAIN_PLAN B.2, built 2026-08-18). Before driving, the
tank pivots in place at --scan-throttle of max wheel speed until it has
turned a full circle AND ray coverage reaches --scan-coverage, so the grid
holds the whole room instead of the forward wedge. --skip-scan disables it.

    /mnt/ssd/tank_venv/bin/python control_node_v2.py --dry-run --goal 2.0 0.0
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np

import wavefront as wf
from ray_extractor_v2 import (BAND_Z_MAX, BAND_Z_MIN, N_RAYS, RAY_MAX,
                              OccupancyGridV2)
from floor_plane import FloorPlane
from safety import SafetyConfig, SafetyLayer
from startup_scan import PivotScan
from sensor_geom import (body_forward_velocity, load_level_rotation,
                         load_lidar_offset, load_yaw_offset, pointcloud2_to_xyz,
                         quat_to_matrix, yaw_from_matrix,
                         matrix_to_quat)
from step_logger import StepLogger
from tank_runtime_v2 import LOOKAHEADS_M, TankPolicyV2, cmd_to_wheels

import sys, os                                                   # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim"))
import tank_spec_sim as S                                        # noqa: E402

# THIS FILE NO LONGER EXISTS IN THE REPO, deliberately: the pre-v3 training
# checkpoints were removed on 2026-08-24 as superseded (CLAUDE.md 11.7 had
# already demoted them to reference baselines). Running this node directly
# will fail on the missing file, which is the honest outcome - it drives the
# retired 112-dim v2 contract, and the live node is control_node_v3.py.
#
# The v2 node is KEPT because control_node_v3 imports Ros2SourceV2 from it,
# so deleting the module would break the live path; only its checkpoint is
# gone. Recover it with `git show 47b97bd^:checkpoints/v2b_model_3999_FINAL.pt`
# if a v2 replay is ever needed.
DEFAULT_CKPT = "checkpoints/v2b_model_3999_FINAL.pt"

# +/-45 deg on a 32-ray fan. See the module docstring.
V2_FORWARD_ARC = (0, 1, 2, 3, 4, 28, 29, 30, 31)

WAYPOINT_EVERY = 5          # 10 Hz, matches sim/tank_task.py WAYPOINT_EVERY
PLAN_RES_M = S.PLAN_RES_M   # 0.10


# ---------------------------------------------------------------------------
# planning
# ---------------------------------------------------------------------------

def plan_waypoints(grid: OccupancyGridV2, robot_xy, goal_xy,
                   footprint_m: float = S.FOOTPRINT_RADIUS_M):
    """Two lookahead waypoints off a wavefront field. (waypoints, geodesic_m).

    The 5 cm sensing grid is max-pooled to the 10 cm planning grid: a coarse
    cell is blocked if ANY fine cell inside it is, which is the conservative
    direction and matches how the sim builds its planner field.

    Returns ([], inf) when the goal is unreachable, which the caller must treat
    as "stop", never as "drive straight at it".
    """
    occ = grid.occupied_mask()
    n = occ.shape[0]
    m = n // 2
    coarse = occ[:2 * m, :2 * m].reshape(m, 2, m, 2).any(axis=(1, 3))

    blocked = wf.inflate(coarse, footprint_m / PLAN_RES_M)
    ox, oy = grid.origin
    spec = wf.GridSpec(res=PLAN_RES_M,
                       origin_x=ox + 0.5 * PLAN_RES_M,
                       origin_y=oy + 0.5 * PLAN_RES_M,
                       width=m, height=m)

    gx, gy = float(goal_xy[0]), float(goal_xy[1])
    gix, giy = spec.world_to_cell(gx, gy)
    if not spec.in_bounds(gix, giy):
        # Goal outside the window: steer at the in-window cell closest to it,
        # so a distant goal still produces a route instead of nothing.
        gix = int(np.clip(gix, 0, m - 1))
        giy = int(np.clip(giy, 0, m - 1))
    if blocked[giy, gix]:
        blocked[giy, gix] = False        # never let inflation swallow the goal

    dist = wf.distance_field_m(blocked, spec, [spec.cell_to_world(gix, giy)])
    rix, riy = spec.world_to_cell(float(robot_xy[0]), float(robot_xy[1]))
    rix = int(np.clip(rix, 0, m - 1))
    riy = int(np.clip(riy, 0, m - 1))
    geo = float(dist[riy, rix])
    if not np.isfinite(geo):
        return [], float("inf")

    wps = wf.waypoints(dist, spec, (float(robot_xy[0]), float(robot_xy[1])),
                       LOOKAHEADS_M)
    if len(wps) < 2:
        return [], geo
    return wps, geo


# ---------------------------------------------------------------------------
# ROS source
# ---------------------------------------------------------------------------

class Ros2SourceV2:
    """Pose and cloud in the LEVELLED odom frame, floor at z = 0.

    All four calibrations from CLAUDE.md section 11.3 are applied here, since
    each of them produced plausible-looking output while being wrong.
    """

    def __init__(self, cloud_topic="/cloud_registered", odom_topic="/Odometry",
                 floor_z=None):
        import rclpy
        from nav_msgs.msg import Odometry
        from rclpy.node import Node
        from sensor_msgs.msg import PointCloud2

        self.rclpy = rclpy
        if not rclpy.ok():
            rclpy.init()
        self.node = Node("control_node_v2")
        self.R = load_level_rotation()
        self.off = load_lidar_offset()
        self.yaw_off = load_yaw_offset()
        # FLOOR. `floor_z=None` means TRACK IT, which is the default and the
        # right answer. A hand-typed constant has to be correct AND the tilt
        # calibration behind it has to still be true; on 2026-08-17 neither
        # was, the band of the day - 0.07-0.35 m, the lid is 0.48 since
        # 2026-09-08 - ended up 0.32-0.60 m above the real floor, and the
        # tank drove through a bag it reported as clear road.
        #
        # The tracker fits a PLANE, so it corrects the floor height and any
        # residual mount tilt together. Tilt is the half that matters at
        # range: 4 degrees displaces a point 3 m out by 21 cm, which was most
        # of the 28 cm band this was written against and is half of the 41 cm
        # band today. Passing an explicit --floor-z still works and pins it.
        self.floor_z = None if floor_z is None else float(floor_z)
        self.floor = FloorPlane() if floor_z is None else None

        self.pose = None
        self.pose6 = None               # full 6 DOF, for the recorder only
        self.twist = None
        self.sensor_z = None
        self._cloud = None
        self.t_odom = None
        self.t_cloud = None
        self.node.create_subscription(Odometry, odom_topic, self._odom, 20)
        self.node.create_subscription(PointCloud2, cloud_topic, self._cb, 5)

    def _odom(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        xyz = self.R @ np.array([p.x, p.y, p.z])
        # Levelled sensor height, for the floor fit's rigid-mount anchor:
        # the floor is always LIDAR_HEIGHT_M below this, whatever FAST-LIO's
        # z does, because cloud and odometry drift together.
        self.sensor_z = float(xyz[2])
        # R M R.T, not R M, and it is worth knowing why before touching it.
        # FAST-LIO initialises its world frame on the sensor's own attitude,
        # so `self.R` is BOTH the FL-world -> levelled rotation AND the
        # lidar -> chassis one, they are the same mount tilt. Composing
        # levelled <- FLworld <- lidar <- chassis therefore gives R M R.T, and
        # what comes out is the CHASSIS orientation rather than the sensor's.
        Rc = self.R @ quat_to_matrix(q.x, q.y, q.z, q.w) @ self.R.T
        yaw = yaw_from_matrix(Rc)
        # THE WHOLE ORIENTATION, kept for the offline reconstruction only.
        # `yaw_from_matrix` on the line above is the lossy read the policy
        # wants; roll, pitch and z are sub-voxel on a flat floor and fatal to
        # a photorealistic fit, and they cannot be recovered from a session
        # that never stored them. Nothing on the driving path reads this.
        #
        # THE YAW ALIGNMENT IS APPLIED HERE AND IT IS NOT OPTIONAL. `Rc` above
        # is the orientation FAST-LIO reports, which is aligned to the LIDAR;
        # the LiDAR is mounted -5.33 deg off the tank's forward axis
        # (CLAUDE.md 11.3 defect 4) and `self.pose` below corrects for it with
        # `yaw + self.yaw_off`. Storing the uncorrected `Rc` would leave this
        # field 5.33 deg from the pose the same row's `pose_xy_yaw` carries,
        # and an offline pass following the comment in `_record` literally
        # would build a room rotated 5.33 deg from every drive log - a small
        # enough error to look like a bad calibration rather than a bug.
        # Pre-multiplying by Rz is exactly additive in yaw, so the corrected
        # matrix reads back `yaw + yaw_off`, which is `self.pose[2]` exactly.
        # THE DRIVING PATH IS UNTOUCHED: `yaw` above is still read off the
        # uncorrected matrix, so `self.pose` is computed as it always was.
        cy, sy = math.cos(self.yaw_off), math.sin(self.yaw_off)
        r_align = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
        self.pose6 = (float(xyz[0]), float(xyz[1]), float(xyz[2]),
                      *matrix_to_quat(r_align @ Rc))
        px, py = self.off
        c, s = math.cos(yaw), math.sin(yaw)
        # FAST-LIO reports the SENSOR pose; the policy reasons about the chassis
        self.pose = (float(xyz[0]) - (px * c - py * s),
                     float(xyz[1]) - (px * s + py * c),
                     yaw + self.yaw_off)
        t = msg.twist.twist
        self.twist = (t.linear.x, t.linear.y, t.angular.z)
        self.t_odom = time.monotonic()

    def _cb(self, msg):
        pts = pointcloud2_to_xyz(msg)
        if pts is None or not len(pts):
            return
        pts = pts.copy() @ self.R.T
        if self.floor is None:
            pts[:, 2] -= self.floor_z
        else:
            # Refit from this scan, then re-express every point as a height
            # ABOVE THE FITTED PLANE. Objects lying on the floor only ever
            # push returns up, so the per-patch minimum the fit uses is
            # unbiased however cluttered the floor gets.
            xy = self.pose[:2] if self.pose is not None else (0.0, 0.0)
            self.floor.update(pts, xy, sensor_z=self.sensor_z)
            if not self.floor.ready:
                return                      # no plane yet, so no cloud yet
            pts[:, 2] = self.floor.height_above(pts)
        self._cloud = pts
        self.t_cloud = time.monotonic()

    def poll(self):
        self.rclpy.spin_once(self.node, timeout_sec=0.0)

    def take_cloud(self):
        c, self._cloud = self._cloud, None
        return c

    def shutdown(self):
        self.node.destroy_node()
        self.rclpy.shutdown()


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="v2 one-network control node")
    ap.add_argument("--goal", nargs=2, type=float, required=True,
                    metavar=("X", "Y"))
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT)
    ap.add_argument("--config", default="tank_hw_config.json")
    ap.add_argument("--cloud-topic", default="/cloud_registered")
    ap.add_argument("--odom-topic", default="/Odometry")
    ap.add_argument("--floor-z", type=float, default=None,
                    help="pin the floor height instead of tracking it. Leave "
                         "unset: the tracker also absorbs mount tilt drift, "
                         "which a constant cannot.")
    ap.add_argument("--time-scale", type=float, default=1.0,
                    help="k: loop runs k times slower, velocities scale by k. "
                         "v2 needs 1.0: V_MAX 0.31 makes the whole action box "
                         "executable, so there is nothing to dilate "
                         "(RETRAIN_PLAN G.5.9). Experiments only.")
    ap.add_argument("--scan-throttle", type=float, default=0.30,
                    help="startup pivot wheel speed as a fraction of "
                         "--max-wheel. 0.30 gives 1.27 rad/s of yaw, under "
                         "the ~2 rad/s FAST-LIO divergence limit")
    ap.add_argument("--scan-turns", type=float, default=2.0,
                    help="full rotations the startup scan must complete. Two "
                         "turns at 30%% throttle is about 10 s: the first "
                         "maps the room, the second doubles the samples per "
                         "cell so low objects cross the occupied threshold")
    ap.add_argument("--scan-coverage", type=float, default=0.70,
                    help="ray coverage fraction the scan must reach. A pivot "
                         "measured 70-94% on the real robot")
    ap.add_argument("--scan-timeout", type=float, default=25.0,
                    help="give up on the scan after this many seconds and "
                         "drive anyway. Two turns take ~10 s; the margin "
                         "covers a slow first coverage fill (RETRAIN_PLAN B.2)")
    ap.add_argument("--skip-scan", action="store_true",
                    help="drive immediately, no startup pivot")
    ap.add_argument("--max-wheel", type=float, default=8.18,
                    help="keep at or below 8.18; above it the bridge clips each "
                         "wheel independently and destroys the differential")
    ap.add_argument("--stop-distance", type=float, default=0.25)
    ap.add_argument("--arrival-radius", type=float, default=0.25)
    ap.add_argument("--relative-goals", action="store_true",
                    help="goal is relative to wherever the tank starts")
    ap.add_argument("--dry-run", action="store_true",
                    help="run and log everything, never command a motor")
    ap.add_argument("--max-seconds", type=float, default=120.0)
    ap.add_argument("--log-dir", default="logs")
    a = ap.parse_args()

    policy = TankPolicyV2(a.checkpoint)
    print(f"  policy    : {a.checkpoint}")
    print(f"  rays      : {N_RAYS} @ {RAY_MAX} m, band {BAND_Z_MIN}-{BAND_Z_MAX} m")
    print(f"  floor     : {'TRACKED from the cloud' if a.floor_z is None else f'pinned at {a.floor_z:+.3f} m'}")
    print(f"  time scale: {a.time_scale}   max wheel: {a.max_wheel} rad/s")
    print("  DRY RUN - no motor commands\n" if a.dry_run else "")

    src = Ros2SourceV2(a.cloud_topic, a.odom_topic, a.floor_z)
    grid = OccupancyGridV2(z_min=BAND_Z_MIN, z_max=BAND_Z_MAX)
    safety = SafetyLayer(SafetyConfig(stop_distance=a.stop_distance,
                                      forward_arc=V2_FORWARD_ARC,
                                      max_wheel_radps=a.max_wheel))
    logger = StepLogger(a.log_dir,
                        name=time.strftime("drive_v2_%Y-%m-%d_%H-%M-%S.jsonl"))

    bridge = None
    if not a.dry_run:
        from motor_bridge import (DEFAULT_ADDRESS, DEFAULT_BUS, HiwonderEMM,
                                  MotorBridge, load_config, open_smbus)
        cfg = load_config(a.config)
        # open_smbus takes a BUS NUMBER, and the address is a separate argument.
        bus = open_smbus(int(cfg.get("i2c_bus", DEFAULT_BUS)))
        board = HiwonderEMM(bus, int(cfg.get("address", DEFAULT_ADDRESS)))
        bridge = MotorBridge(board, cfg)
        # Register 0x14 is VOLATILE: it resets to 0 ("no motor") on every power
        # cycle, and with type 0 the board silently refuses to drive.
        bridge.configure_board()
        print(f"  motors    : bus {cfg.get('i2c_bus', DEFAULT_BUS)} "
              f"addr 0x{int(cfg.get('address', DEFAULT_ADDRESS)):02x}, "
              f"battery {board.read_battery_v():.2f} V")

    print("  waiting for odom and a first cloud ...")
    t0 = time.monotonic()
    while (src.pose is None or src.t_cloud is None) and time.monotonic() - t0 < 20:
        src.poll()
        time.sleep(0.01)
    if src.pose is None:
        print("  no /Odometry. Start the L2 node FIRST, then FAST-LIO.")
        return 2
    if src.t_cloud is None:
        print(f"  no cloud on {a.cloud_topic}.")
        return 2

    goal = (float(a.goal[0]), float(a.goal[1]))
    if a.relative_goals:
        x0, y0, yaw0 = src.pose
        c, s = math.cos(yaw0), math.sin(yaw0)
        goal = (x0 + goal[0] * c - goal[1] * s, y0 + goal[0] * s + goal[1] * c)
    print(f"  goal      : ({goal[0]:.2f}, {goal[1]:.2f}) odom frame")

    scan = None
    if not a.skip_scan:
        scan = PivotScan(a.max_wheel, throttle=a.scan_throttle,
                         turns=a.scan_turns, coverage_target=a.scan_coverage,
                         max_seconds=a.scan_timeout)
        print(f"  scan      : pivot at {a.scan_throttle:.0%} throttle, "
              f"{a.scan_turns:g} turn(s), coverage target {a.scan_coverage:.2f}, "
              f"timeout {a.scan_timeout:g} s\n")
    else:
        print("  scan      : SKIPPED\n")

    # Config header, HANDOFF 0.3 defect 6: without this a run cannot be
    # reconstructed from its log. The 08-17 drive's --floor-z is unknown to
    # this day because v2 logged nothing about how it was launched.
    logger.event("config",
                 goal=[goal[0], goal[1]], relative=bool(a.relative_goals),
                 checkpoint=a.checkpoint, time_scale=float(a.time_scale),
                 max_wheel=float(a.max_wheel),
                 stop_distance=float(a.stop_distance),
                 arrival_radius=float(a.arrival_radius),
                 floor_z=("tracked" if a.floor_z is None else float(a.floor_z)),
                 scan=(None if a.skip_scan else
                       {"throttle": a.scan_throttle, "turns": a.scan_turns,
                        "coverage": a.scan_coverage, "timeout": a.scan_timeout}),
                 dry_run=bool(a.dry_run), max_seconds=float(a.max_seconds))

    k = float(a.time_scale)
    dt = k / S.CONTROL_HZ
    wps, geo = [], float("inf")
    rays = np.full(N_RAYS, RAY_MAX, dtype=np.float32)
    valid = np.zeros(N_RAYS, dtype=np.float32)
    low = np.full(N_RAYS, 1.5, dtype=np.float32)
    step = 0
    reason = "max_seconds"
    next_t = time.monotonic()
    prev_xy, prev_t, prev_yaw = None, None, 0.0
    last_odom_t = None
    v = w = 0.0          # held between odom frames, not re-zeroed

    try:
        while time.monotonic() - t0 < a.max_seconds:
            src.poll()
            if src.pose is None:
                continue
            x, y, yaw = src.pose
            safety.feed_odom(src.t_odom)
            # Only on a GENUINELY NEW pose, and timed by the odometry clock.
            # FAST-LIO publishes at 12 Hz while this loop runs near 33 Hz, so
            # feeding every iteration divides one 83 ms frame of motion by the
            # 30 ms loop period and overstates speed by 2.7x - enough to trip
            # the divergence latch on a stationary tank, and enough to make
            # obs idx 10/11 read zero twice then spike.
            new_odom = src.t_odom is not None and src.t_odom != last_odom_t
            if new_odom:
                if not safety.feed_pose(x, y, src.t_odom):
                    print("  localisation implausible - FAST-LIO likely diverged")
                    reason = "diverged"
                    break

            cloud = src.take_cloud()
            if cloud is not None:
                grid.update(cloud, (x, y), yaw)
                rays, vb = grid.extract_rays_v2((x, y), yaw)
                valid = vb.astype(np.float32)
                low = grid.extract_low_rays((x, y), yaw)
                policy.push_scan(rays, valid, low)
                safety.feed_scan(src.t_cloud)

            # velocity: differentiate the pose. FAST-LIO never populates twist.
            if new_odom:
                if prev_xy is not None and src.t_odom > prev_t:
                    h = src.t_odom - prev_t
                    v = body_forward_velocity((x - prev_xy[0]) / h,
                                              (y - prev_xy[1]) / h, yaw)
                    # yaw rate on the WRAPPED difference: raw yaw - prev_yaw
                    # puts a 2*pi spike through obs idx 11 every time the
                    # heading crosses +/-pi.
                    dyaw = math.atan2(math.sin(yaw - prev_yaw),
                                      math.cos(yaw - prev_yaw))
                    w = dyaw / h
                prev_xy, prev_t, prev_yaw = (x, y), src.t_odom, yaw
                last_odom_t = src.t_odom

            if step % WAYPOINT_EVERY == 0:
                wps, geo = plan_waypoints(grid, (x, y), goal)

            dist_goal = math.hypot(goal[0] - x, goal[1] - y)
            scanning = scan is not None and not scan.done
            if dist_goal < a.arrival_radius and not scanning:
                reason = "arrived"
                break

            if scanning:
                # STARTUP PIVOT. Runs BEFORE the policy so the grid holds the
                # whole room, not the forward wedge. Goes through the safety
                # layer like every other command: a pure pivot has zero
                # forward component, so the forward-arc hard stop lets it
                # through even nose-to-wall (safety.py, BLOCKED IS NOT A FULL
                # STOP). Watchdogs and estop still apply.
                cov = grid.coverage((x, y), yaw)
                if scan.update(yaw, time.monotonic(), cov):
                    how = "TIMED OUT, map may be thin" if scan.timed_out else "complete"
                    print(f"  scan {how}: {scan.elapsed_hint}")
                    logger.event("scan_done", timed_out=scan.timed_out,
                                 rotation_deg=math.degrees(scan.rotation),
                                 coverage=scan.coverage)
                    # the policy must not inherit a stale first frame: its
                    # ring already holds the latest scans pushed above, and
                    # v, w below are real, so nothing else to reset
                swl, swr = scan.wheels()
                safety.set_goal_valid(True)     # the scan IS the task for now
                st = safety.filter(swl, swr, rays)
            elif not wps:
                safety.set_goal_valid(False)
                st = safety.filter(0.0, 0.0, rays)
            else:
                safety.set_goal_valid(True)
                # velocities scale by k so per-step displacement matches training
                cv, cw = policy.step((x, y, yaw), wps, v / k, w / k,
                                     is_final=(geo < LOOKAHEADS_M[1]))
                wl, wr = cmd_to_wheels(cv * k, cw * k)
                st = safety.filter(wl, wr, rays)

            if bridge is not None:
                bridge.set_wheel_speeds(st.wl, st.wr)

            logger.step(step=step, phase=("scan" if scanning else "drive"),
                       x=x, y=y, yaw=yaw, v=v, w=w,
                       rays=rays.tolist(), valid=valid.tolist(),
                       low=low.tolist(),
                       wps=[list(p) for p in wps], geo=geo,
                       wl=st.wl, wr=st.wr, state=st.state)

            if step % 25 == 0:
                phase = f"SCAN {scan.elapsed_hint}" if scanning else                         f"goal {dist_goal:.2f} geo {geo:.2f}"
                print(f"  {step:5d}  pos ({x:+.2f},{y:+.2f}) yaw {math.degrees(yaw):+6.1f}  "
                      f"{phase}  "
                      f"minray {rays.min():.2f}  valid {int(valid.sum())}/{N_RAYS}  "
                      f"wheels {st.wl:+.2f},{st.wr:+.2f}  {st.state}")

            step += 1
            next_t += dt
            time.sleep(max(0.0, next_t - time.monotonic()))
    except KeyboardInterrupt:
        reason = "interrupted"
    finally:
        if bridge is not None:
            bridge.stop()
        logger.event("stopped", reason=reason, steps=step)
        logger.close()
        src.shutdown()

    print(f"\n  stopped: {reason} after {step} steps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
