"""50 Hz control node: FAST-LIO2 + occupancy grid + TankPolicy + motors.

    LiDAR cloud ---> OccupancyGrid ---> 16 rays (10 Hz) --.
    FAST-LIO2 odom -> pose, v, w ------------------------->|
    goal list -----> dist, bearing ---------------------->  TankPolicy (50 Hz)
                                                              |
                                                        SafetyLayer
                                                              |
                                                        MotorBridge

The loop itself (`control_loop`) takes a SensorSource and knows nothing about
ROS, so it can be exercised against a simulated robot off-hardware. The ROS 2
wiring lives in Ros2Source at the bottom and is imported lazily, so this file
loads on a machine with no rclpy.

Run on the Jetson (after motor_calibrate.py has produced tank_hw_config.json):

    # bench, tracks in the air, motors DISABLED - validation ladder step 1
    python3 control_node.py --dry-run --goal 2.0 0.0

    # open floor, goal 2 m straight ahead - ladder step 2
    python3 control_node.py --goal 2.0 0.0 --max-wheel 8.0

    # a route
    python3 control_node.py --goal 2.0 0.0 --goal 2.0 1.5 --goal 0.0 0.0

--max-wheel caps wheel speed for early drives; raise it as confidence grows.
--dry-run runs the whole stack and logs every step but never commands a motor.
Ctrl-C always stops the motors.
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass

import numpy as np

from ray_extractor import BAND_Z_MAX, BAND_Z_MIN, RAY_COUNT, RAY_MAX, OccupancyGrid
from safety import SafetyConfig, SafetyLayer
# Pure-numpy geometry and calibration loaders. They live in their own module so
# the measurement scripts can import them without dragging in torch, which this
# file needs and a machine doing only sensing work may not have installed.
from sensor_geom import (  # noqa: F401  (re-exported for existing callers)
    LEVEL_CALIB_PATH,
    LIDAR_OFFSET_PATH,
    YAW_ALIGN_PATH,
    body_forward_velocity,
    load_level_rotation,
    load_lidar_offset,
    load_yaw_offset,
    pointcloud2_to_xyz,
    quat_to_matrix,
    yaw_from_matrix,
    yaw_from_quat,
)
from step_logger import StepLogger
from tank_runtime import ARRIVAL_RADIUS, CONTROL_HZ, TankPolicy

DRIVER_CKPT = "/mnt/ssd/simTankJetson/checkpoints/model_2200.pt"
NAV_CKPT = "/mnt/ssd/simTankJetson/checkpoints/model_3798.pt"


# ---------------------------------------------------------------------------
# Sensor source interface
# ---------------------------------------------------------------------------

class SensorSource:
    """What the control loop needs from the outside world.

    All poses and clouds are in the FAST-LIO2 odom frame, metres, floor at
    z = 0. Yaw is radians, counter-clockwise positive.
    """

    def poll(self) -> None:
        """Service callbacks. Called once per control step."""

    def pose(self):
        """(x, y, yaw) or None if no odom has arrived yet."""
        raise NotImplementedError

    def velocity(self):
        """(v, w): body forward m/s and yaw rate rad/s."""
        raise NotImplementedError

    def cloud(self):
        """Latest (N, 3) odom-frame cloud, or None if unchanged/absent."""
        raise NotImplementedError

    def odom_time(self) -> float | None:
        raise NotImplementedError

    def cloud_time(self) -> float | None:
        raise NotImplementedError

    def shutdown(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Loop
# ---------------------------------------------------------------------------

@dataclass
class LoopConfig:
    rate_hz: float = CONTROL_HZ
    # Time dilation. The policy was trained for 0.5 m/s but this drivetrain
    # tops out near 0.36, so the frozen driver sees a velocity error it can
    # never close and rails both wheels, leaving no differential for steering.
    # Running the loop k times slower while scaling every velocity by k makes
    # the per-step displacement identical to training:
    #     (v_policy / k) * (k / 50) = v_policy / 50
    # Distances (goal, rays) stay in real metres and are untouched.
    time_scale: float = 1.0
    # Velocity from the wheel encoders instead of differentiated LiDAR pose.
    # FAST-LIO publishes at 12 Hz, so a centimetre of position noise becomes
    # ~0.12 m/s of velocity noise, comparable to the speed itself, and time
    # dilation multiplies that by k. The board closes its own speed loop at
    # 50 Hz and tracks commands to about 1%, which is far cleaner. The cost is
    # blindness to track slip, which is the smaller error of the two.
    # Goals given in the robot's current frame rather than the odom frame.
    # FAST-LIO's origin is wherever it started, so after a few drives an
    # absolute goal can already be behind the tank. Relative goals mean
    # "1 m ahead of where I am now", which is what bench testing wants.
    # Suppress the wheel DIFFERENTIAL for the first N seconds. At t=0 the
    # driver's history is all zeros and v is zero; in sim the wheels respond
    # instantly so the net leaves that corner immediately, but the real
    # gearboxes take ~0.5 s, and the arbitrary output it produces meanwhile is
    # applied the whole time. Measured: ~18 steps of hard turning with the goal
    # dead ahead. Forcing both wheels to their mean until the robot is actually
    # moving removes it. Diagnostic as much as fix - see RETRAIN_PLAN 2.9.
    straight_start_s: float = 0.0
    relative_goals: bool = False
    vel_from_wheels: bool = False
    wheel_radius: float = 0.044
    track_width: float = 0.32     # measured: w = 0.1377*(wr-wl) -> r/0.1377
    ray_divisor: int = 5          # rays refresh every N control steps (50/5 = 10 Hz)
    arrival_radius: float = ARRIVAL_RADIUS
    dry_run: bool = False
    max_steps: int | None = None
    print_every: int = 50
    goal_timeout_s: float = 60.0


def control_loop(
    source: SensorSource,
    policy: TankPolicy,
    bridge,
    safety: SafetyLayer,
    logger: StepLogger | None,
    goals: list[tuple[float, float]],
    grid: OccupancyGrid | None = None,
    cfg: LoopConfig | None = None,
    clock=time.monotonic,
    sleep=time.sleep,
) -> dict:
    """Run the control loop. Returns a summary dict."""
    cfg = cfg or LoopConfig()
    grid = grid or OccupancyGrid(z_min=BAND_Z_MIN, z_max=BAND_Z_MAX)
    k = float(cfg.time_scale)
    if k <= 0.0:
        raise ValueError("time_scale must be positive")
    dt = k / cfg.rate_hz

    policy.reset()
    if bridge is not None:
        bridge.reset_odometry()

    rays = np.full(RAY_COUNT, RAY_MAX, dtype=np.float32)
    goals = list(goals)
    goals_anchored = not cfg.relative_goals
    goal_i = 0
    reached = 0
    step = 0
    goal_started = clock()
    next_t = clock()
    worst_period = 0.0
    last_tick = None
    stopped_reason = "completed"

    try:
        while True:
            if cfg.max_steps is not None and step >= cfg.max_steps:
                stopped_reason = "max_steps"
                break
            if goal_i >= len(goals):
                stopped_reason = "all goals reached"
                break

            source.poll()
            pose = source.pose()
            if pose is None:
                # no odom yet: hold still, let the watchdog speak
                safety.set_goal_valid(False)
                st = safety.filter(0.0, 0.0, rays)
                if bridge is not None and not cfg.dry_run:
                    bridge.set_wheel_speeds(st.wl, st.wr)
                next_t += dt
                sleep(max(0.0, next_t - clock()))
                step += 1
                continue

            x, y, yaw = pose
            if cfg.relative_goals and not goals_anchored:
                c_, s_ = math.cos(yaw), math.sin(yaw)
                goals = [(x + gx * c_ - gy * s_, y + gx * s_ + gy * c_)
                         for gx, gy in goals]
                goals_anchored = True
                print(f"[control] goals anchored to pose ({x:.2f}, {y:.2f}, "
                      f"{math.degrees(yaw):.0f} deg): "
                      + ", ".join(f"({a:.2f}, {b:.2f})" for a, b in goals))
            v, w = source.velocity()
            safety.feed_odom(source.odom_time())
            # Plausibility, not just freshness. A diverged FAST-LIO keeps
            # publishing fresh nonsense; only this catches it.
            safety.feed_pose(x, y)

            # -- perception: refresh the grid and the rays at ~10 Hz --------
            cloud = source.cloud()
            if cloud is not None and len(cloud):
                grid.update(cloud, (x, y))
                safety.feed_scan(source.cloud_time())
            if step % cfg.ray_divisor == 0:
                rays = grid.extract_rays((x, y), yaw)

            # -- goal bookkeeping -------------------------------------------
            gx, gy = goals[goal_i]
            dist, bearing = TankPolicy.goal_polar(x, y, yaw, gx, gy)
            if dist < cfg.arrival_radius:
                reached += 1
                goal_i += 1
                goal_started = clock()
                if logger:
                    logger.event("goal_reached", index=goal_i - 1, x=gx, y=gy,
                                 pose=[x, y, yaw])
                print(f"[control] goal {goal_i}/{len(goals)} reached at "
                      f"({x:.2f}, {y:.2f})")
                if bridge is not None and not cfg.dry_run:
                    bridge.stop()
                continue
            if clock() - goal_started > cfg.goal_timeout_s:
                stopped_reason = f"timed out on goal {goal_i}"
                break
            safety.set_goal_valid(True)

            # -- measured wheel speeds --------------------------------------
            if bridge is not None:
                jl, jr = bridge.read_wheel_speeds()
            else:
                jl = jr = 0.0

            # -- policy ------------------------------------------------------
            if cfg.vel_from_wheels and bridge is not None:
                rw = cfg.wheel_radius
                v = 0.5 * (jl + jr) * rw
                w = (jr - jl) * rw / cfg.track_width

            # Into the policy's (dilated) velocity units, out to real ones.
            wl, wr = policy.step(dist, bearing, v * k, w * k,
                                 jl * k, jr * k, rays)
            if k != 1.0:
                wl /= k
                wr /= k
            if cfg.straight_start_s > 0.0 and step * dt < cfg.straight_start_s:
                wl = wr = 0.5 * (wl + wr)

            # -- safety and actuation ---------------------------------------
            st = safety.filter(wl, wr, rays)
            if bridge is not None and not cfg.dry_run:
                bridge.set_wheel_speeds(st.wl, st.wr)

            # -- logging -----------------------------------------------------
            if logger:
                extra = {}
                if logger.log_obs:
                    # the exact vectors fed to both networks, for replaying a
                    # step offline against the sim
                    extra["nav_obs"] = policy.last.get("nav_obs")
                    extra["driver_obs"] = policy.last.get("driver_obs")
                    extra["nav_action"] = policy.last.get("nav_action")
                    extra["cmd"] = [policy.last.get("cmd_v"), policy.last.get("cmd_w")]
                logger.step(
                    dist=dist, bearing=bearing, v=v, w=w, jl=jl, jr=jr,
                    rays=[round(float(r), 3) for r in rays],
                    wl_policy=wl, wr_policy=wr, wl=st.wl, wr=st.wr,
                    safety=st.state, pose=[x, y, yaw], goal=[gx, gy],
                    min_fwd_ray=st.min_forward_ray, **extra,
                )

            if cfg.print_every and step % cfg.print_every == 0:
                print(f"[control] {step:6d} goal {goal_i} d={dist:5.2f}m "
                      f"b={math.degrees(bearing):+6.1f}deg v={v:+5.2f} w={w:+5.2f} "
                      f"wl={st.wl:+6.2f} wr={st.wr:+6.2f} minray={st.min_forward_ray:4.2f} "
                      f"[{st.state}]")

            # -- pacing -------------------------------------------------------
            now = clock()
            if last_tick is not None:
                worst_period = max(worst_period, now - last_tick)
            last_tick = now
            next_t += dt
            lag = next_t - clock()
            if lag < -dt:
                # fell behind by more than a full period; resync rather than
                # spiral, and make the overrun visible
                next_t = clock()
                if logger:
                    logger.event("loop_overrun", step=step, lag=-lag)
            sleep(max(0.0, lag))
            step += 1

    except KeyboardInterrupt:
        stopped_reason = "interrupted"
    finally:
        if bridge is not None:
            try:
                bridge.stop()
            except Exception:  # noqa: BLE001
                pass

    summary = {
        "steps": step,
        "goals_reached": reached,
        "goals_total": len(goals),
        "reason": stopped_reason,
        "worst_loop_period_ms": round(worst_period * 1000.0, 2),
    }
    print(f"[control] stopped: {stopped_reason}; {reached}/{len(goals)} goals, "
          f"{step} steps, worst loop period {summary['worst_loop_period_ms']} ms")
    return summary


# ---------------------------------------------------------------------------
# ROS 2 wiring (imported lazily; absent on a dev machine)
# ---------------------------------------------------------------------------

class Ros2Source(SensorSource):
    """FAST-LIO2 odometry and registered cloud over ROS 2.

    Defaults match FAST-LIO2's usual output topics. The cloud is expected in
    the odom frame; `floor_z` is subtracted so heights are floor-relative,
    matching the sim sensing band. Get it from
    ray_extractor.calibrate_floor_offset() on a stationary scan.
    """

    def __init__(
        self,
        odom_topic: str = "/Odometry",
        cloud_topic: str = "/cloud_registered",
        floor_z: float = 0.0,
        twist_frame: str = "body",
        node_name: str = "tank_control",
        level_R=None,
        vel_source: str = "diff",
        vel_ema: float = 0.6,
        lidar_offset=(0.0, 0.0),
        yaw_offset: float = 0.0,
    ):
        import rclpy
        from nav_msgs.msg import Odometry
        from rclpy.node import Node
        from sensor_msgs.msg import PointCloud2

        self._rclpy = rclpy
        if not rclpy.ok():
            rclpy.init()
        self.node = Node(node_name)
        self.floor_z = float(floor_z)
        self.twist_frame = twist_frame
        # Gravity alignment. Identity when the mount is level; see
        # load_level_rotation() for why FAST-LIO needs this.
        self.level_R = np.eye(3) if level_R is None else np.asarray(
            level_R, dtype=np.float64)
        self._level_is_identity = np.allclose(self.level_R, np.eye(3))
        self.lidar_offset = (float(lidar_offset[0]), float(lidar_offset[1]))
        self._has_offset = (abs(self.lidar_offset[0]) > 1e-6
                            or abs(self.lidar_offset[1]) > 1e-6)
        self.yaw_offset = float(yaw_offset)

        self._pose = None
        self._vel = (0.0, 0.0)
        # FAST-LIO2 never populates the twist field of its Odometry message
        # (laserMapping.cpp has no reference to it), so body velocity has to be
        # differentiated from the pose. Zeros here are not harmless: the frozen
        # driver's 28-dim observation carries v and w twelve times over, and a
        # driver told the robot never moves winds its output to full scale.
        self.vel_source = vel_source
        self.vel_ema = float(vel_ema)
        self._prev_xy_yaw = None
        self._prev_stamp = None
        self._v_f = 0.0
        self._w_f = 0.0
        self._cloud = None
        self._cloud_seq = 0
        self._last_consumed_seq = -1
        self._t_odom = None
        self._t_cloud = None

        self.node.create_subscription(Odometry, odom_topic, self._on_odom, 10)
        self.node.create_subscription(PointCloud2, cloud_topic, self._on_cloud, 5)
        print(f"[ros2] subscribed to {odom_topic} and {cloud_topic}")

    def _on_odom(self, msg) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        t = msg.twist.twist

        if self._level_is_identity:
            yaw = yaw_from_quat(q.x, q.y, q.z, q.w)
            self._pose = self._to_chassis(p.x, p.y, yaw)
            if self.twist_frame == "body":
                v = t.linear.x
            else:
                v = body_forward_velocity(t.linear.x, t.linear.y, yaw)
            w = t.angular.z
        else:
            R = self.level_R
            # Position onto level axes.
            pos = R @ np.array([p.x, p.y, p.z])
            # Chassis orientation in the level frame. The sensor is rotated by
            # R^T relative to the chassis, so R_level_chassis = R @ R_wb @ R.T
            # and yaw is then rotation about true vertical.
            yaw = yaw_from_matrix(R @ quat_to_matrix(q.x, q.y, q.z, q.w) @ R.T)
            self._pose = self._to_chassis(float(pos[0]), float(pos[1]), yaw)

            lin = np.array([t.linear.x, t.linear.y, t.linear.z])
            ang = np.array([t.angular.x, t.angular.y, t.angular.z])
            if self.twist_frame == "body":
                # Body twist is in the tilted IMU frame; R takes it to chassis
                # axes, where x is the robot's true forward direction.
                v = float((R @ lin)[0])
            else:
                lin_l = R @ lin
                v = body_forward_velocity(float(lin_l[0]), float(lin_l[1]), yaw)
            # Yaw rate must be about TRUE vertical, not the tilted z.
            w = float((R @ ang)[2])

        if self.vel_source == "diff":
            v, w = self._diff_velocity(self._pose, msg)
        self._vel = (v, w)
        self._t_odom = time.monotonic()

    def _to_chassis(self, x: float, y: float, yaw: float):
        """Sensor pose -> tank pose: undo the mount offset, then the rotation.

        Order matters. The (px, py) offset was measured in the SENSOR's frame
        by the pivot test, so it must be removed using the REPORTED yaw. Only
        then is the yaw itself corrected onto the chassis centreline.
        """
        if self._has_offset:
            px, py = self.lidar_offset
            c, s = math.cos(yaw), math.sin(yaw)
            x, y = x - (px * c - py * s), y - (px * s + py * c)
        return (x, y, yaw + self.yaw_offset)

    @staticmethod
    def _wrap(a: float) -> float:
        return (a + math.pi) % (2.0 * math.pi) - math.pi

    def _diff_velocity(self, pose, msg):
        """Body forward speed and yaw rate, differentiated from the pose.

        Uses the message stamp rather than arrival time so jitter in the ROS
        callback does not turn into velocity noise. Smoothed with an EMA
        because odometry arrives at ~12 Hz and raw differences of a pose with
        centimetre noise are far noisier than the sim values the policy was
        trained on.
        """
        st = msg.header.stamp
        t = float(st.sec) + float(st.nanosec) * 1e-9
        x, y, yaw = pose
        prev, prev_t = self._prev_xy_yaw, self._prev_stamp
        self._prev_xy_yaw, self._prev_stamp = (x, y, yaw), t
        if prev is None or prev_t is None:
            return self._v_f, self._w_f
        dt = t - prev_t
        if dt <= 1e-4 or dt > 1.0:
            return self._v_f, self._w_f
        px, py, pyaw = prev
        # Project displacement onto the heading held over the interval.
        mid = pyaw + 0.5 * self._wrap(yaw - pyaw)
        v_raw = ((x - px) * math.cos(mid) + (y - py) * math.sin(mid)) / dt
        w_raw = self._wrap(yaw - pyaw) / dt
        a = self.vel_ema
        self._v_f = a * self._v_f + (1.0 - a) * v_raw
        self._w_f = a * self._w_f + (1.0 - a) * w_raw
        return self._v_f, self._w_f

    def _on_cloud(self, msg) -> None:
        pts = pointcloud2_to_xyz(msg)
        if pts is not None and len(pts):
            pts = pts.copy()
            if not self._level_is_identity:
                # Level the cloud BEFORE the height band is applied, otherwise
                # "height above floor" is measured along a slanted axis.
                pts = pts @ self.level_R.T
            pts[:, 2] -= self.floor_z
            self._cloud = pts
            self._cloud_seq += 1
            self._t_cloud = time.monotonic()

    def poll(self) -> None:
        self._rclpy.spin_once(self.node, timeout_sec=0.0)

    def pose(self):
        return self._pose

    def velocity(self):
        return self._vel

    def cloud(self):
        if self._cloud is None or self._cloud_seq == self._last_consumed_seq:
            return None
        self._last_consumed_seq = self._cloud_seq
        return self._cloud

    def odom_time(self):
        return self._t_odom

    def cloud_time(self):
        return self._t_cloud

    def shutdown(self) -> None:
        try:
            self.node.destroy_node()
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Tank 50 Hz control node")
    ap.add_argument("--goal", action="append", nargs=2, type=float, metavar=("X", "Y"),
                    required=True, help="odom-frame goal; repeat for a route")
    ap.add_argument("--driver-ckpt", default=DRIVER_CKPT)
    ap.add_argument("--nav-ckpt", default=NAV_CKPT)
    ap.add_argument("--config", default="tank_hw_config.json")
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--dry-run", action="store_true",
                    help="run everything and log, but never command a motor")
    ap.add_argument("--max-wheel", type=float, default=18.0,
                    help="wheel speed cap in rad/s; lower this for early drives")
    ap.add_argument("--stop-distance", type=float, default=0.25)
    ap.add_argument("--floor-z", type=float, default=0.0,
                    help="odom z of the floor, subtracted from the cloud")
    ap.add_argument("--odom-topic", default="/Odometry")
    ap.add_argument("--cloud-topic", default="/cloud_registered")
    ap.add_argument("--twist-frame", default="body", choices=["body", "odom"])
    ap.add_argument("--arrival-radius", type=float, default=ARRIVAL_RADIUS,
                    help="how close counts as arrived. The sim value 0.15 m is "
                         "under half the robot's own 0.18 m radius and the real "
                         "tank plateaus around 0.155 m, so it never trips and "
                         "orbits the goal instead. 0.25 is realistic.")
    ap.add_argument("--straight-start", type=float, default=0.0,
                    help="seconds to force both wheels to their mean at launch, "
                         "suppressing the off-distribution startup transient")
    ap.add_argument("--relative-goals", action="store_true",
                    help="treat goals as offsets from the tank's current pose "
                         "(x forward, y left) instead of odom-frame absolutes")
    ap.add_argument("--vel-from-wheels", action="store_true",
                    help="derive v and w from the encoders rather than from "
                         "differentiated FAST-LIO pose (much lower noise)")
    ap.add_argument("--track-width", type=float, default=0.32,
                    help="effective track width in m, for encoder-derived yaw")
    ap.add_argument("--time-scale", type=float, default=1.0,
                    help="slow the loop by this factor and scale velocities up "
                         "to match, so the policy's per-step motion equals "
                         "training. Use maxwheel_trained/maxwheel_real.")
    ap.add_argument("--vel-source", default="diff", choices=["diff", "twist"],
                    help="FAST-LIO leaves twist at zero, so 'diff' "
                         "differentiates the pose. 'twist' trusts the message.")
    ap.add_argument("--vel-ema", type=float, default=0.6,
                    help="smoothing on the differentiated velocity, 0 = none")
    ap.add_argument("--yaw-align", default=YAW_ALIGN_PATH,
                    help="LiDAR yaw mounting offset from measure_yaw_align.py")
    ap.add_argument("--lidar-offset", default=LIDAR_OFFSET_PATH,
                    help="LiDAR mount offset file from measure_lidar_offset.py")
    ap.add_argument("--level-calib", default=LEVEL_CALIB_PATH,
                    help="gravity-alignment file from measure_tilt.py; "
                         "identity if missing")
    ap.add_argument("--log-obs", action="store_true")
    args = ap.parse_args()

    goals = [(float(x), float(y)) for x, y in args.goal]
    print(f"[control] {len(goals)} goal(s): {goals}")

    policy = TankPolicy(args.driver_ckpt, args.nav_ckpt, device="cpu")
    print(f"[control] policy loaded\n  driver {args.driver_ckpt}\n  nav    {args.nav_ckpt}")

    bridge = None
    if args.dry_run:
        print("[control] DRY RUN: motors will not be commanded")
    else:
        from motor_bridge import connect
        bridge = connect(args.config)
        print(f"[control] motors ready (cap {args.max_wheel} rad/s)")

    from motor_bridge import load_config as _load_hw
    hw_cfg = _load_hw(args.config)

    safety = SafetyLayer(SafetyConfig(
        stop_distance=args.stop_distance,
        max_wheel_radps=args.max_wheel,
    ))
    level_R = load_level_rotation(args.level_calib)
    source = Ros2Source(args.odom_topic, args.cloud_topic, args.floor_z,
                        args.twist_frame, level_R=level_R,
                        vel_source=args.vel_source, vel_ema=args.vel_ema,
                        lidar_offset=load_lidar_offset(args.lidar_offset),
                        yaw_offset=load_yaw_offset(args.yaw_align))

    try:
        with StepLogger(args.log_dir, log_obs=args.log_obs) as logger:
            logger.header({
                "driver_ckpt": args.driver_ckpt, "nav_ckpt": args.nav_ckpt,
                "goals": goals, "dry_run": args.dry_run,
                "max_wheel": args.max_wheel, "stop_distance": args.stop_distance,
            })
            print(f"[control] logging to {logger.path}")
            control_loop(source, policy, bridge, safety, logger, goals,
                         cfg=LoopConfig(dry_run=args.dry_run,
                                        time_scale=args.time_scale,
                                        arrival_radius=args.arrival_radius,
                                        straight_start_s=args.straight_start,
                                        relative_goals=args.relative_goals,
                                        vel_from_wheels=args.vel_from_wheels,
                                        wheel_radius=float(
                                            hw_cfg.get("wheel_radius_m", 0.044)),
                                        track_width=args.track_width))
    finally:
        source.shutdown()
        if bridge is not None:
            bridge.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
