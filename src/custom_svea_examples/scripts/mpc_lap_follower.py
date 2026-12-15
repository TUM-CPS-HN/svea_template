#!/usr/bin/env python3

import ast
import math
import time
import threading
import numpy as np

from rclpy.duration import Duration
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy, QoSHistoryPolicy
from rclpy.time import Time

from custom_svea_core.interfaces import LocalizationInterface, ActuationInterface, ShowPath
from custom_svea_core.controllers.mpc_lap_follower import MPCLapFollowerController
from custom_svea_core import rosonic as rx

from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String, Float32, ColorRGBA
from visualization_msgs.msg import Marker


def parse_traffic_lights(val):
    if isinstance(val, str):
        return ast.literal_eval(val) if val.strip() else []
    return val or []


class mpc_lap_follower(rx.Node):
    """
    Follower MPC superellipse lap-tracking node.

    Independently obeys all traffic lights while maintaining a target angular gap
    behind a leader vehicle using the leader's position and velocity from its
    odometry topic.
    """

    MPC_DELTA_TIME = 0.2
    CTRL_DELTA_TIME = 0.05  # 20 Hz low-level control loop

    # Deterministic durations matching traffic_light.py (when alpha = 0.0)
    GREEN_TIME = 5.0
    YELLOW_TIME = 2.0
    RED_TIME = 5.0
    YG_TIME = 2.0

    # General & traffic-light parameters
    max_velocity = rx.Parameter(0.8)
    is_sim = rx.Parameter(True)
    traffic_lights = rx.Parameter("[]", evaluate=parse_traffic_lights)

    # Follower / platoon parameters
    leader_odom_topic = rx.Parameter("/svea_a/odometry/local")
    desired_gap_deg = rx.Parameter(12.0)
    min_gap_deg = rx.Parameter(6.0)
    cauchy_delta_deg = rx.Parameter(4.0)
    w_gap = rx.Parameter(600.0)
    leader_timeout = rx.Parameter(0.5)  # [s] older leader data -> brake to a stop

    # Real-hardware feedforward + PI speed controller parameters (used when is_sim=False)
    vel_ff_gain = rx.Parameter(0.62)
    vel_kp = rx.Parameter(0.40)
    vel_ki = rx.Parameter(0.80)
    vel_int_limit = rx.Parameter(0.25)

    # Interfaces
    actuation = ActuationInterface()
    localizer = LocalizationInterface()
    path = ShowPath()

    def on_startup(self):
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._odom_ready = threading.Event()

        self.lights_cfg = []
        for item in self.traffic_lights:
            name = str(item[0])
            lx = float(item[1])
            ly = float(item[2])
            phase_offset = float(item[3]) if len(item) > 3 else 0.0
            self.lights_cfg.append(
                {
                    "name": name,
                    "pos": (lx, ly),
                    "offset": phase_offset,
                    "state": None,
                    "time_left": None,
                    "stamp_sec": None,
                }
            )

        self.mpc_controller = MPCLapFollowerController(
            self,
            max_lights=max(4, len(self.lights_cfg)),
            max_velocity=float(self.max_velocity),
            desired_gap_deg=float(self.desired_gap_deg),
            min_gap_deg=float(self.min_gap_deg),
            cauchy_delta_deg=float(self.cauchy_delta_deg),
            w_gap=float(self.w_gap),
        )

        # Leader state from odometry (position + velocity directly, no speed estimator)
        self._leader_phi = None
        self._leader_omega = 0.0
        self._leader_vel = 0.0
        self._leader_last_seen = None
        self._logged_first_leader = False

        # Shared control targets between MPC worker thread and 20 Hz control loop
        self.target_steering = 0.0
        self.target_velocity = 0.0
        self.last_cmd_vel = 0.0
        self.vel_err_int = 0.0
        self._start_time_sec = self.get_clock().now().nanoseconds / 1e9

        # Subscribe to leader odometry (position + forward velocity)
        odom_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.leader_sub = self.create_subscription(
            Odometry,
            str(self.leader_odom_topic),
            self._leader_odom_cb,
            odom_qos,
        )

        # Subscribe to each traffic light's state and remaining phase time
        self._light_subs = []
        for idx, cfg in enumerate(self.lights_cfg):
            lname = cfg["name"]
            s_sub = self.create_subscription(
                String,
                f"/{lname}/state",
                lambda msg, i=idx: self._light_state_cb(i, msg),
                10,
            )
            t_sub = self.create_subscription(
                Float32,
                f"/{lname}/time_left",
                lambda msg, i=idx: self._light_time_cb(i, msg),
                10,
            )
            self._light_subs.extend([s_sub, t_sub])

        # Safety lock parameters (matching mpc_lap_traffic.py)
        self.safety_lock = False
        self.k_th = 0.15
        self.k_v = 0.40
        self.c = 0.25
        self.points_limit = 5
        self._logged_first_scan = False

        self.actuation.disable_difflock()

        # Relative topics resolve cleanly inside this vehicle's namespace (e.g. /svea_b/scan)
        scan_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.scan_subscriber = self.create_subscription(
            LaserScan, "scan", self.lidar_callback, scan_qos
        )
        self.safe_zone_pub = self.create_publisher(Marker, "safe_zone_visual", 10)
        self.target_gap_pub = self.create_publisher(Marker, "target_gap_visual", 10)

        # Mark localization ready only after at least one valid TF-transformed odom arrives
        self.localizer.add_callback(self._on_odom_received)

        # 20 Hz low-level actuation loop on main thread
        self.create_timer(self.CTRL_DELTA_TIME, self.control_loop)

        # Dedicated background thread for IPOPT solves
        self._mpc_thread = threading.Thread(target=self._mpc_worker, daemon=True)
        self._mpc_thread.start()

        self.get_logger().info(
            f"mpc_lap_follower started (is_sim={self.is_sim}, max_v={self.max_velocity:.2f} m/s, "
            f"leader='{self.leader_odom_topic}', desired_gap={self.desired_gap_deg:.1f} deg, "
            f"min_gap={self.min_gap_deg:.1f} deg, cauchy_delta={self.cauchy_delta_deg:.1f} deg)"
        )

    def on_shutdown(self):
        self._stop_event.set()
        self.actuation.send_control(0.0, 0.0)

    def _on_odom_received(self, _msg):
        if not self._odom_ready.is_set():
            x, y, yaw, _ = self.localizer.get_state()
            self.get_logger().info(
                f"Follower first localized odometry: pos=({x:.2f}, {y:.2f}), yaw={math.degrees(yaw):.1f} deg"
            )
            self._odom_ready.set()

    def _leader_odom_cb(self, msg: Odometry):
        """Read leader (x, y) position in map frame and forward velocity directly from odometry."""
        lx = float(msg.pose.pose.position.x)
        ly = float(msg.pose.pose.position.y)

        src_frame = (msg.header.frame_id or "").lstrip("/")
        if src_frame and src_frame != "map":
            ps = PoseStamped()
            ps.header = msg.header
            ps.header.stamp = Time().to_msg()
            ps.pose = msg.pose.pose
            try:
                ps_map = self.localizer.tf_buffer.transform(
                    ps, "map", timeout=Duration(seconds=0.05)
                )
                lx = float(ps_map.pose.position.x)
                ly = float(ps_map.pose.position.y)
            except Exception:
                return

        now_sec = self.get_clock().now().nanoseconds / 1e9
        rx_l = lx - self.mpc_controller.xc
        ry_l = ly - self.mpc_controller.yc
        r_l = max(1.0, math.hypot(rx_l, ry_l))
        phi = math.atan2(ry_l, rx_l)
        v_lead = max(0.0, float(msg.twist.twist.linear.x))
        omega = v_lead / r_l

        with self._lock:
            self._leader_phi = phi
            self._leader_vel = v_lead
            self._leader_omega = omega
            self._leader_last_seen = now_sec

        if not self._logged_first_leader:
            self._logged_first_leader = True
            self.get_logger().info(
                f"First leader odometry received from '{self.leader_odom_topic}': "
                f"pos=({lx:.2f}, {ly:.2f}), v={v_lead:.2f} m/s, phi={math.degrees(phi):.1f} deg"
            )

    def _light_state_cb(self, idx: int, msg: String):
        with self._lock:
            self.lights_cfg[idx]["state"] = msg.data

    def _light_time_cb(self, idx: int, msg: Float32):
        now_sec = self.get_clock().now().nanoseconds / 1e9
        with self._lock:
            self.lights_cfg[idx]["time_left"] = float(msg.data)
            self.lights_cfg[idx]["stamp_sec"] = now_sec

    def _get_forbidden_windows(self, cfg: dict, now_sec: float):
        """Compute upcoming (Y_s - curr, R_e - curr) intervals [s] over the MPC horizon."""
        horizon_sec = self.mpc_controller.N * self.mpc_controller.dt_val
        forb_dur = self.YELLOW_TIME + self.RED_TIME + self.YG_TIME  # 9.0 s
        cycle_T = forb_dur + self.GREEN_TIME                        # 14.0 s

        state = cfg["state"]
        tl = cfg["time_left"]
        stamp = cfg["stamp_sec"]

        if state is not None and tl is not None and stamp is not None:
            tl_now = max(0.0, tl - max(0.0, now_sec - stamp))

            if state == "Gr":
                ys0 = tl_now
                re0 = tl_now + forb_dur
            elif state == "YR":
                ys0 = -(self.YELLOW_TIME - tl_now)
                re0 = tl_now + self.RED_TIME + self.YG_TIME
            elif state == "Rd":
                ys0 = -(self.YELLOW_TIME + (self.RED_TIME - tl_now))
                re0 = tl_now + self.YG_TIME
            else:  # 'YG'
                ys0 = -(self.YELLOW_TIME + self.RED_TIME + (self.YG_TIME - tl_now))
                re0 = tl_now

            windows = []
            for k in range(3):
                ys_k = ys0 + k * cycle_T
                re_k = re0 + k * cycle_T
                if re_k > 0.0 and ys_k <= horizon_sec:
                    windows.append((ys_k, re_k))
            return windows

        # Fallback deterministic schedule if no traffic_light message received yet
        t_rel = now_sec - self._start_time_sec - cfg["offset"]
        k0 = math.floor((t_rel + self.YELLOW_TIME) / cycle_T)
        windows = []
        for k in (k0 - 1, k0, k0 + 1):
            ys = k * cycle_T - self.YELLOW_TIME
            re = ys + forb_dur
            ys_rel = ys - t_rel
            re_rel = re - t_rel
            if re_rel > 0.0 and ys_rel <= horizon_sec:
                windows.append((ys_rel, re_rel))
        return windows

    def lidar_callback(self, msg: LaserScan):
        if not self._logged_first_scan:
            self._logged_first_scan = True
            self.get_logger().info(
                f"Follower first LiDAR scan received: {len(msg.ranges)} beams"
            )

        _, _, _, vel = self.localizer.get_state()
        ranges = np.asarray(msg.ranges, dtype=float)
        angles = msg.angle_min + (np.arange(len(ranges)) * msg.angle_increment)
        speed_mag = abs(vel)
        thresholds = (
            (1.0 - (np.abs(angles) / max(1e-6, abs(msg.angle_max))))
            * (self.k_th + self.k_v * speed_mag)
            + self.c
        )

        valid = (
            np.isfinite(ranges)
            & (ranges >= max(0.02, msg.range_min))
            & (ranges <= msg.range_max)
        )
        count = int(np.sum(valid & (ranges < thresholds)))

        if self.safety_lock and count == 0:
            self.get_logger().info("Follower safety lock deactivated.")
            with self._lock:
                self.safety_lock = False
        elif not self.safety_lock and count > self.points_limit:
            self.get_logger().warn(
                f"Follower safety lock activated ({count} beams inside zone)!"
            )
            with self._lock:
                self.safety_lock = True
                self.target_steering = 0.0
                self.target_velocity = 0.0
                self.vel_err_int = 0.0
                self.last_cmd_vel = 0.0
            self.actuation.send_control(0.0, 0.0)

        marker = Marker()
        marker.header.frame_id = msg.header.frame_id
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "safe_zone"
        marker.id = 0
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.scale.x = 0.05
        marker.color = ColorRGBA(r=1.0, g=0.4, b=0.0, a=1.0)

        step = max(1, len(angles) // 180)
        x_coords = thresholds[::step] * np.cos(angles[::step])
        y_coords = thresholds[::step] * np.sin(angles[::step])
        marker.points = [
            Point(x=float(px), y=float(py), z=0.0)
            for px, py in zip(x_coords, y_coords)
        ]
        self.safe_zone_pub.publish(marker)

    def _publish_target_gap_marker(self, des_phi: float):
        """Publish a sphere on the superellipse at the follower's instantaneous target angle."""
        theta = -0.224
        Rx, Ry, n = 7.86, 7.30, self.mpc_controller.n
        # Convert map polar angle around (xc, yc) into superellipse local angle
        local_phi = des_phi - theta
        c_p, s_p = math.cos(local_phi), math.sin(local_phi)
        two_n = 2 * n
        r = ((c_p / Rx) ** two_n + (s_p / Ry) ** two_n) ** (-1.0 / two_n)
        u, v = r * c_p, r * s_p
        ct, st = math.cos(theta), math.sin(theta)
        tx = self.mpc_controller.xc + ct * u - st * v
        ty = self.mpc_controller.yc + st * u + ct * v

        marker = Marker()
        marker.header.frame_id = "map"
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "target_gap"
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = float(tx)
        marker.pose.position.y = float(ty)
        marker.pose.position.z = 0.30
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.35
        marker.scale.y = 0.35
        marker.scale.z = 0.35
        marker.color = ColorRGBA(r=1.0, g=0.0, b=0.9, a=0.9)
        self.target_gap_pub.publish(marker)

    def control_loop(self):
        """20 Hz low-level actuation loop."""
        if not self._odom_ready.is_set():
            self.actuation.send_control(0.0, 0.0)
            return

        _, _, _, vel = self.localizer.get_state()

        with self._lock:
            locked = self.safety_lock
            steer_cmd = self.target_steering
            v_target = self.target_velocity

        if locked:
            with self._lock:
                self.vel_err_int = 0.0
                self.last_cmd_vel = 0.0
            self.actuation.send_control(0.0, 0.0)
            return

        if self.is_sim:
            with self._lock:
                self.last_cmd_vel = v_target
            self.actuation.send_control(steer_cmd, v_target)
            return

        # Real-hardware closed-loop Feedforward + PI velocity controller
        if v_target <= 0.02:
            with self._lock:
                self.vel_err_int = 0.0
                self.last_cmd_vel = 0.0
            self.actuation.send_control(steer_cmd, 0.0)
            return

        v_meas = max(0.0, float(vel))
        err = v_target - v_meas
        with self._lock:
            int_lim = float(self.vel_int_limit)
            self.vel_err_int = float(
                np.clip(self.vel_err_int + err * self.CTRL_DELTA_TIME, -int_lim, int_lim)
            )
            cmd_vel = (
                float(self.vel_ff_gain) * v_target
                + float(self.vel_kp) * err
                + float(self.vel_ki) * self.vel_err_int
            )
            cmd_vel = float(np.clip(cmd_vel, 0.0, float(self.max_velocity)))
            self.last_cmd_vel = cmd_vel

        self.actuation.send_control(steer_cmd, -1.0 * cmd_vel)

    def _mpc_worker(self):
        """Dedicated background thread running follower IPOPT solves."""
        while not self._stop_event.is_set():
            if not self._odom_ready.is_set():
                self._stop_event.wait(0.05)
                continue

            t_start = time.perf_counter()
            now_sec = self.get_clock().now().nanoseconds / 1e9

            with self._lock:
                locked = self.safety_lock
                curr_steer = self.target_steering
                lights_snapshot = [dict(c) for c in self.lights_cfg]
                lead_phi = self._leader_phi
                lead_seen = self._leader_last_seen
                lead_omega = self._leader_omega
                lead_vel = self._leader_vel

            if locked:
                self._stop_event.wait(self.MPC_DELTA_TIME)
                continue

            x, y, yaw, vel = self.localizer.get_state()

            lights_payload = []
            light_status_strs = []
            for cfg in lights_snapshot:
                wins = self._get_forbidden_windows(cfg, now_sec)
                lights_payload.append({"pos": cfg["pos"], "windows": wins})
                st_lbl = cfg["state"] or "sched"
                tl_lbl = f"{cfg['time_left']:.1f}s" if cfg["time_left"] is not None else "-"
                light_status_strs.append(f"{cfg['name']}:{st_lbl}({tl_lbl})")

            # Build leader predicted polar angles over k = 1..N from leader position & velocity
            leader_angles = None
            gap_str = "no-leader"
            if lead_phi is not None and lead_seen is not None:
                age = max(0.0, now_sec - lead_seen)
                if age <= float(self.leader_timeout):
                    phi_now = lead_phi + lead_omega * age
                    dt_mpc = self.mpc_controller.dt_val
                    leader_angles = [
                        phi_now + (k + 1) * dt_mpc * lead_omega
                        for k in range(self.mpc_controller.N)
                    ]
                    fol_phi = math.atan2(
                        y - self.mpc_controller.yc, x - self.mpc_controller.xc
                    )
                    gap_rad = math.atan2(
                        math.sin(phi_now - fol_phi), math.cos(phi_now - fol_phi)
                    )
                    gap_str = (
                        f"{math.degrees(gap_rad):.1f}deg "
                        f"(des={self.desired_gap_deg:.0f}, vL={lead_vel:.2f}m/s)"
                    )
                    self._publish_target_gap_marker(
                        phi_now - self.mpc_controller.desired_gap_rad
                    )
                else:
                    gap_str = f"stale({age:.1f}s), stopping"

            full_state = [x, y, yaw, vel, curr_steer]
            steering_cmd, velocity_cmd = self.mpc_controller.compute_control(
                full_state, lights_payload, leader_angles=leader_angles
            )
            solve_ms = (time.perf_counter() - t_start) * 1000.0

            with self._lock:
                if not self.safety_lock:
                    self.target_steering = steering_cmd
                    self.target_velocity = velocity_cmd

            optimal_states = self.mpc_controller.get_optimal_states()
            if optimal_states is not None:
                thetas = optimal_states[2, :]
                xs = (optimal_states[0, :] + 0.15 * np.cos(thetas)).tolist()
                ys = (optimal_states[1, :] + 0.15 * np.sin(thetas)).tolist()
                self.path.publish_path(xs, ys)

            rear_x = x - 0.15 * np.cos(yaw)
            rear_y = y - 0.15 * np.sin(yaw)
            L1 = (
                self.mpc_controller.ax * rear_x
                + self.mpc_controller.ay * rear_y
                + self.mpc_controller.p
            )
            L2 = (
                self.mpc_controller.bx * rear_x
                + self.mpc_controller.by * rear_y
                + self.mpc_controller.q
            )
            n_dist = float(
                (L1 ** (2 * self.mpc_controller.n) + L2 ** (2 * self.mpc_controller.n))
                ** (1.0 / (2 * self.mpc_controller.n))
            )

            self.get_logger().info(
                f"[MPC Follower] pos=({x:.2f}, {y:.2f}), v={vel:.2f}, d_n={n_dist:.3f}, "
                f"gap={gap_str} | target: steer={np.degrees(steering_cmd):.1f} deg, "
                f"v_ref={velocity_cmd:.2f} | solve={solve_ms:.0f}ms | "
                f"lights: {', '.join(light_status_strs)}"
            )

            elapsed = time.perf_counter() - t_start
            self._stop_event.wait(max(0.01, self.MPC_DELTA_TIME - elapsed))


if __name__ == "__main__":
    mpc_lap_follower.main()
