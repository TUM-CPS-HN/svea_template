#!/usr/bin/env python3

import ast
import math
import numpy as np

from custom_svea_core.interfaces import LocalizationInterface
from custom_svea_core.controllers.mpc_lap import MPCLapController
from custom_svea_core.interfaces import ActuationInterface, ShowPath
from custom_svea_core import rosonic as rx

from sensor_msgs.msg import LaserScan
from std_msgs.msg import String, Float32, ColorRGBA
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Point


def parse_traffic_lights(val):
    if isinstance(val, str):
        return ast.literal_eval(val) if val.strip() else []
    return val or []


class mpc_lap_traffic(rx.Node):
    """
    MPC superellipse lap-tracking node with known-schedule traffic lights
    and LiDAR safety zone for tum_d_floor2.
    """

    MPC_DELTA_TIME = 0.2

    # Deterministic durations matching traffic_light.py (when alpha = 0.0)
    GREEN_TIME = 5.0
    YELLOW_TIME = 2.0
    RED_TIME = 5.0
    YG_TIME = 2.0

    max_velocity = rx.Parameter(1.0)
    is_sim = rx.Parameter(True)
    traffic_lights = rx.Parameter(
        "[['light_a', 8.00, -1.33], ['light_b', 17.15, 5.20], ['light_c', 10.20, 12.95]]",
        evaluate=parse_traffic_lights,
    )

    # Interfaces
    actuation = ActuationInterface()
    localizer = LocalizationInterface()
    path = ShowPath()

    def on_startup(self):
        self.lights_cfg = []
        for idx, item in enumerate(self.traffic_lights):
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

        self.mpc_controller = MPCLapController(
            self,
            max_lights=max(4, len(self.lights_cfg)),
            max_velocity=float(self.max_velocity),
        )
        self.current_steering = 0.0
        self._start_time_sec = self.get_clock().now().nanoseconds / 1e9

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

        # Safety lock parameters (matching pure_pursuit_parking_interactive.py)
        self.safety_lock = False
        self.k_th = 0.15
        self.k_v = 0.35
        self.c = 0.2
        self.points_limit = 5
        self._logged_first_scan = False

        self.actuation.enable_difflock()

        scan_topic = f'/{"svea_a" if self.is_sim else "self"}/scan'
        self.scan_subscriber = self.create_subscription(
            LaserScan, scan_topic, self.lidar_callback, 1
        )

        self.safe_zone_pub = self.create_publisher(Marker, "/safe_zone_visual", 10)
        self.lap_ref_pub = self.create_publisher(Marker, "/lap_reference_visual", 10)
        self._lap_ref_pts = self._sample_superellipse_points(num_pts=500)

        self.create_timer(self.MPC_DELTA_TIME, self.mpc_loop)
        self.create_timer(1.0, self.publish_lap_reference)
        self.publish_lap_reference()

        self.get_logger().info(
            f"mpc_lap_traffic started (is_sim={self.is_sim}, max_v={self.max_velocity:.2f} m/s) "
            f"with {len(self.lights_cfg)} traffic lights: {[c['name'] for c in self.lights_cfg]}"
        )

    def _light_state_cb(self, idx: int, msg: String):
        self.lights_cfg[idx]["state"] = msg.data

    def _light_time_cb(self, idx: int, msg: Float32):
        self.lights_cfg[idx]["time_left"] = float(msg.data)
        self.lights_cfg[idx]["stamp_sec"] = self.get_clock().now().nanoseconds / 1e9

    def _get_forbidden_windows(self, cfg: dict, now_sec: float):
        """
        Compute upcoming (Y_s - curr, R_e - curr) intervals [s] over the MPC horizon.
        Forbidden interval covers Yellow-to-Red ('YR') + Red ('Rd') + Red-Yellow ('YG').
        """
        horizon_sec = self.mpc_controller.N * self.mpc_controller.dt_val
        forb_dur = self.YELLOW_TIME + self.RED_TIME + self.YG_TIME  # 9.0 s
        cycle_T = forb_dur + self.GREEN_TIME                        # 14.0 s

        state = cfg["state"]
        tl = cfg["time_left"]
        stamp = cfg["stamp_sec"]

        if state is not None and tl is not None and stamp is not None:
            # Adjust time_left for any slight elapsed time since message arrival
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

        # Fallback deterministic clock schedule if no traffic_light node is publishing
        t_rel = now_sec - self._start_time_sec - cfg["offset"]
        # Match traffic_light.py startup in 'Rd' -> 'YG' -> 'Gr' -> 'YR':
        # Forbidden in [0, Rd + YG) = [0, 7), Green in [7, 12), YR in [12, 14) -> shift by -2s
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
                f"First LiDAR scan received: {len(msg.ranges)} beams"
            )

        state = self.localizer.get_state()
        _, _, _, vel = state
        ranges = np.array(msg.ranges)
        angles = msg.angle_min + (np.arange(len(ranges)) * msg.angle_increment)
        thresholds = (
            (1.0 - (np.abs(angles) / msg.angle_max))
            * (self.k_th + self.k_v * max(0.0, vel))
            + self.c
        )

        condition_met = ranges < thresholds
        count = int(np.sum(condition_met))
        if self.safety_lock and count == 0:
            self.get_logger().info("Safety lock deactivated.")
            self.safety_lock = False
        elif not self.safety_lock and count > self.points_limit:
            self.get_logger().info("Safety lock activated.")
            self.safety_lock = True

        # Draw the Safe Zone in Foxglove
        marker = Marker()
        marker.header.frame_id = msg.header.frame_id
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "safe_zone"
        marker.id = 0
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.scale.x = 0.05
        marker.color = ColorRGBA(r=1.0, g=1.0, b=0.0, a=1.0)

        x_coords = thresholds * np.cos(angles)
        y_coords = thresholds * np.sin(angles)
        marker.points = [
            Point(x=float(px), y=float(py), z=0.0)
            for px, py in zip(x_coords, y_coords)
        ]
        self.safe_zone_pub.publish(marker)

    def _sample_superellipse_points(self, num_pts=500):
        # Match MPCLapController parameters: center=(9.11, 5.82), theta=-0.224, Rx=7.86, Ry=7.30, n=4
        theta = -0.224
        Rx, Ry, n = 7.86, 7.30, self.mpc_controller.n
        xc, yc = self.mpc_controller.xc, self.mpc_controller.yc
        t = np.linspace(0.0, 2.0 * np.pi, num_pts, endpoint=False)
        ct, st = np.cos(t), np.sin(t)
        u = Rx * np.sign(ct) * (np.abs(ct) ** (1.0 / n))
        v = Ry * np.sign(st) * (np.abs(st) ** (1.0 / n))
        c, s = np.cos(theta), np.sin(theta)
        xs = xc + c * u - s * v
        ys = yc + s * u + c * v
        xs = np.append(xs, xs[0])
        ys = np.append(ys, ys[0])
        return [Point(x=float(px), y=float(py), z=0.25) for px, py in zip(xs, ys)]

    def publish_lap_reference(self):
        msg = Marker()
        msg.header.frame_id = "map"
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.ns = "superellipse_lap"
        msg.id = 0
        msg.type = Marker.LINE_STRIP
        msg.action = Marker.ADD
        msg.pose.orientation.w = 1.0
        msg.scale.x = 0.07
        msg.color = ColorRGBA(r=0.0, g=0.95, b=1.0, a=0.9)
        msg.points = self._lap_ref_pts
        self.lap_ref_pub.publish(msg)

    def mpc_loop(self):
        state = self.localizer.get_state()
        x, y, yaw, vel = state
        now_sec = self.get_clock().now().nanoseconds / 1e9

        lights_payload = []
        light_status_strs = []
        for cfg in self.lights_cfg:
            wins = self._get_forbidden_windows(cfg, now_sec)
            lights_payload.append({"pos": cfg["pos"], "windows": wins})
            st_lbl = cfg["state"] or "sched"
            tl_lbl = f"{cfg['time_left']:.1f}s" if cfg["time_left"] is not None else "-"
            light_status_strs.append(f"{cfg['name']}:{st_lbl}({tl_lbl})")

        full_state = [x, y, yaw, vel, self.current_steering]
        steering_cmd, velocity_cmd = self.mpc_controller.compute_control(
            full_state, lights_payload
        )

        optimal_states = self.mpc_controller.get_optimal_states()
        if optimal_states is not None:
            # Convert rear_axle trajectory back to base_link for clean Foxglove display
            thetas = optimal_states[2, :]
            xs = (optimal_states[0, :] + 0.15 * np.cos(thetas)).tolist()
            ys = (optimal_states[1, :] + 0.15 * np.sin(thetas)).tolist()
            self.path.publish_path(xs, ys)

        if self.safety_lock:
            steering_cmd = 0.0
            velocity_cmd = 0.0

        self.current_steering = steering_cmd

        # Compute current n-distance error for logging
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
        n_dist = float((L1 ** (2 * self.mpc_controller.n) + L2 ** (2 * self.mpc_controller.n)) ** (1.0 / (2 * self.mpc_controller.n)))

        self.get_logger().info(
            f"[MPC Lap] pos=({x:.2f}, {y:.2f}), v={vel:.2f}, d_n={n_dist:.3f} | "
            f"cmd: steer={np.degrees(steering_cmd):.1f} deg, vel={velocity_cmd:.2f} m/s | "
            f"lights: {', '.join(light_status_strs)}"
        )

        if self.is_sim:
            self.actuation.send_control(steering_cmd, velocity_cmd)
        else:
            self.actuation.send_control(steering_cmd, -1.0 * velocity_cmd)


if __name__ == "__main__":
    mpc_lap_traffic.main()
