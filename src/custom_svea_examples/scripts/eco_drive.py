#! /usr/bin/env python3
"""Eco-drive node: Pure Pursuit 4-corner steering + 4-side longitudinal MPC.

Steering (20 Hz):
  Exact 4-corner straight-leg Pure Pursuit from pure_pursuit.py:
  tracks the active straight side towards the next corner waypoint and switches
  to the next side when remaining distance <= WAYPOINT_SWITCH_DISTANCE (0.55 m).
  Only the steering output of PurePursuitController is used.

Speed & traffic lights (1 Hz MPC replan + 20 Hz tracking):
  Unfolds the 4 straight sides into a continuous 1D perimeter coordinate s so
  eco_planner.plan() sees upcoming traffic lights across corners, slows down
  smoothly for corners and red lights, and crosses lights only during green.

Safety (three layers):
  1. The MPC only plans crossings inside green windows.
  2. Stop-line safety net, independent of the MPC: if the next light will not
     be green when the car gets there (or the car cannot clear it before green
     ends), cap speed so the car can still stop before the light.
  3. The dynamic LiDAR safe-zone lock from pure_pursuit.py.
"""

import math
import os
import threading
import time

# Keep the solver's linear algebra on one thread. With the default (one thread
# per core) some IPOPT solves took ~0.8 s and starved the other ROS processes:
# control commands stopped for up to 1 s and the car stalled. Must be set
# before numpy / casadi are imported.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
from rclpy.qos import QoSProfile, QoSDurabilityPolicy
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String, Float32, Bool
from nav_msgs.msg import Path
from geometry_msgs.msg import Point, PoseStamped
from visualization_msgs.msg import Marker

from custom_svea_core import rosonic as rx
from custom_svea_core.interfaces import (
    ActuationInterface, LocalizationInterface, ShowMarker, ShowPath)
from custom_svea_core.controllers.pure_pursuit import PurePursuitController
from custom_svea_examples.eco_planner import Light, PlannerConfig, green_windows, plan
from custom_svea_examples.lap_path import LapPath


class eco_drive(rx.Node):

    CONTROL_DT = 0.05                   # [s] 20 Hz control loop
    REPLAN_DT = 1.0                     # [s] 1 Hz MPC replanning
    TRAJ_LEN = 20
    WAYPOINT_SWITCH_DISTANCE = 0.55     # [m] same corner switch threshold as pure_pursuit.py
    LOOKAHEAD_LIGHTS = 20.0             # [m] plan for lights within this distance ahead
    S_CORRECTION_GAIN = 0.5             # schedule feedback gain on (s_plan - s_car)
    GUARD_DISTANCE = 6.0                # [m] safety net watches lights this close
    GUARD_DECEL = 0.8                   # [m/s^2] braking used by safety net and soft stops
    REPLAN_SYNC_TOL = 0.3               # [m] replan from the plan if the car is this close to it

    points = rx.Parameter([-0.38, 0.96, 15.0, -2.69, 18.13, 10.64, 3.22, 14.32])
    light_names = rx.Parameter(['light_a'])
    light_positions = rx.Parameter([3.34, 0.90])    # x, y per light
    is_sim = rx.Parameter(True)
    w_time = rx.Parameter(0.01)

    actuation = ActuationInterface()
    localizer = LocalizationInterface()
    goal_marker = ShowMarker()
    path_viz = ShowPath()

    def on_startup(self):
        self._points = np.array(self.points, dtype=float).reshape(-1, 2).tolist()
        self.cfg = PlannerConfig(horizon=30.0, w_time=float(self.w_time),
                                 stop_at_goal=False)
        self.path = LapPath(self._points, v_max=self.cfg.v_max, v_corner=0.5)
        self.controller = PurePursuitController()

        # Pure Pursuit segment state (initialised on first odometry)
        self.curr = 0
        self.side_idx = 0
        self.lap_count = 0
        self.in_lead_in = False
        self.goal = self._points[0]
        self.segment_start = None
        self.segment_direction = np.zeros(2)
        self.segment_length = 0.0

        # Traffic lights projected onto the 4 straight sides
        pos = np.array(self.light_positions, dtype=float).reshape(-1, 2)
        self.lights = {}
        for name, (x, y) in zip(self.light_names, pos):
            self.lights[name] = dict(s=self.path.project(x, y), state=None,
                                     time_left=None, stamp=0.0)
            self.create_subscription(String, f'/{name}/state',
                                     lambda m, n=name: self._on_state(n, m), 10)
            self.create_subscription(Float32, f'/{name}/time_left',
                                     lambda m, n=name: self._on_left(n, m), 10)
            self.get_logger().info(
                f"{name} projected to s = {self.lights[name]['s']:.2f} m on the 4-side lap")

        # LiDAR safety lock (from pure_pursuit.py)
        self.safety_lock = False
        self.k_th = 0.15
        self.k_v = 0.35
        self.c = 0.2
        self.points_limit = 5
        self.scan_subscriber = self.create_subscription(
            LaserScan,
            f'/{"svea_a" if self.is_sim else "self"}/scan',
            self.lidar_callback,
            1,
        )
        self.safe_zone_pub = self.create_publisher(Marker, '/safe_zone_visual', 10)

        self.s_car = None          # unwrapped perimeter distance [m]
        self.current = None        # latest MPC Plan
        self.plan_t0 = 0.0
        self.violations = 0        # number of red-light entries (events, not ticks)
        self._on_red_prev = {name: False for name in self.lights}
        self.guard_active = False
        self.v_cmd_prev = 0.0
        self._planning = False
        self._pending_result = None
        self._plan_lock = threading.Lock()

        pub = lambda typ, top, q=10: self.create_publisher(typ, f'~/{top}', q)
        self.pub_v_plan = pub(Float32, 'v_plan')
        self.pub_v_cmd = pub(Float32, 'v_cmd')
        self.pub_v_act = pub(Float32, 'v_actual')
        self.pub_status = pub(String, 'status')
        self.pub_on_red = pub(Bool, 'on_red')
        latched = QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_lap = pub(Path, 'lap_path', latched)

        self.have_odom = False
        self.localizer.add_callback(self.initialize_route)

        self.actuation.enable_difflock()
        self.create_timer(self.CONTROL_DT, self.control_loop)
        self.create_timer(self.REPLAN_DT, self.replan)
        self.create_timer(2.0, self.publish_lap)
        self.get_logger().info(f"4-side lap length {self.path.length:.1f} m. Waiting for lights...")

    # ---------------------------------------------- Pure Pursuit route ----

    def initialize_route(self, odometry):
        self.have_odom = True
        if self.segment_start is not None:
            return

        x, y, _, _ = self.localizer.get_state(odometry)
        pos = np.array([x, y], dtype=float)

        # Find which of the 4 straight sides the car starts on (or if it starts
        # in the lead-in before corner 0, as in floor2.launch.py).
        best_m, best_d2, best_proj = 0, float("inf"), 0.0
        for m in range(self.path.n_sides):
            raw = float((pos - self.path.corners[m]) @ self.path.side_dirs[m])
            clamped = float(np.clip(raw, 0.0, self.path.side_lengths[m]))
            foot = self.path.corners[m] + clamped * self.path.side_dirs[m]
            d2 = float(np.sum((pos - foot) ** 2))
            if d2 < best_d2:
                best_m, best_d2, best_proj = m, d2, raw

        if best_m == 0 and best_proj < 0.0:
            # Car starts before corner 0: drive lead-in to corner 0 first
            self.in_lead_in = True
            self.curr = 0
            self.side_idx = 0
            self.goal = self._points[0]
            self.update_traj(x, y)
            self.s_car = -self.segment_length
        else:
            # Car starts on side best_m heading towards corner (best_m + 1) % n
            self.in_lead_in = False
            self.side_idx = best_m
            self.curr = (best_m + 1) % len(self._points)
            self.goal = self._points[self.curr]
            self.update_traj(x, y)
            self.s_car = self.path.project_on_side(
                x, y, self.side_idx, self.lap_count, self.WAYPOINT_SWITCH_DISTANCE)

        self.goal_marker.place([*self.goal, 0.5], color='blue')

    def progress_along_segment(self, position):
        return max(0.0, float((position - self.segment_start) @ self.segment_direction))

    def update_goal(self):
        if self.in_lead_in:
            self.in_lead_in = False
            self.side_idx = 0
        else:
            self.side_idx = self.curr
            if self.side_idx == 0:
                self.lap_count += 1
        self.curr = (self.side_idx + 1) % len(self._points)
        self.goal = self._points[self.curr]
        self.goal_marker.place([*self.goal, 0.5], color='blue')

    def update_traj(self, x, y):
        start = np.array([x, y], dtype=float)
        displacement = np.asarray(self.goal, dtype=float) - start
        self.segment_length = float(np.linalg.norm(displacement))
        self.segment_direction = (displacement / self.segment_length
                                  if self.segment_length > 0.0 else displacement)
        self.segment_start = start

    # -------------------------------------------------- LiDAR safety ------

    def lidar_callback(self, msg):
        if not self.have_odom:
            return
        _, _, _, vel = self.localizer.get_state()
        ranges = np.array(msg.ranges)
        angles = msg.angle_min + (np.arange(len(ranges)) * msg.angle_increment)
        thresholds = ((1 - (np.abs(angles) / msg.angle_max))
                      * (self.k_th + self.k_v * max(0.0, vel)) + self.c)

        count = int(np.sum(ranges < thresholds))
        if self.safety_lock and count == 0:
            self.get_logger().info("Safety lock deactivated.")
            self.safety_lock = False
        elif not self.safety_lock and count > self.points_limit:
            self.get_logger().info("Safety lock activated.")
            self.safety_lock = True

        marker = Marker()
        marker.header.frame_id = msg.header.frame_id
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = 'safe_zone'
        marker.id = 0
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.scale.x = 0.05
        marker.color.a = 1.0
        marker.color.r = 1.0
        marker.color.g = 1.0
        marker.color.b = 0.0

        x_coords = thresholds * np.cos(angles)
        y_coords = thresholds * np.sin(angles)
        for px, py in zip(x_coords, y_coords):
            pt = Point()
            pt.x = float(px)
            pt.y = float(py)
            pt.z = 0.0
            marker.points.append(pt)
        self.safe_zone_pub.publish(marker)

    # ---------------------------------------------------------- lights ----

    def _on_state(self, name, msg):
        self.lights[name]['state'] = msg.data
        self.lights[name]['stamp'] = time.monotonic()

    def _on_left(self, name, msg):
        self.lights[name]['time_left'] = float(msg.data)

    def _lights_ok(self):
        now = time.monotonic()
        return all(l['state'] is not None and l['time_left'] is not None
                   and now - l['stamp'] < 1.0 for l in self.lights.values())

    def _next_occurrence(self, s_light):
        """Unwrapped coordinate of the next time the car meets this light."""
        L = self.path.length
        k = math.ceil((self.s_car + self.cfg.car_front + 1e-3 - s_light) / L)
        return s_light + k * L

    # ------------------------------------------------------- planning -----

    def replan(self):
        if self._planning or self.s_car is None or not self._lights_ok():
            return
        s0, v0 = self._replan_origin()
        side_snap = int(self.side_idx)

        near = []
        light_snap = {}
        for name, l in self.lights.items():
            s_l = self._next_occurrence(l['s'])
            if s_l - s0 <= self.LOOKAHEAD_LIGHTS:
                st, left = l['state'], l['time_left']
                near.append(Light(s_l, green_windows(st, left), name))
                light_snap[name] = (st, left)

        self._planning = True
        t0 = time.monotonic()
        threading.Thread(
            target=self._solve_worker,
            args=(s0, v0, near, light_snap, side_snap, t0),
            daemon=True,
        ).start()

    def _replan_origin(self):
        """Where the new plan starts.

        Starting from the measured speed every second makes the command jump
        at each replan (speed noise). If the car is on schedule, start from
        where the current plan says it is now instead, so the new plan joins
        the old one smoothly. Use the measured state when the car is off
        schedule, or when a light lies between the car and the planned
        position (the plan must not skip a light the car has not passed).
        """
        _, _, _, v = self.localizer.get_state()
        s_meas, v_meas = float(self.s_car), max(0.0, float(v))
        if self.current is None:
            return s_meas, v_meas
        tp = time.monotonic() - self.plan_t0
        if tp > self.current.t[-1]:
            return s_meas, v_meas
        s_plan = float(np.interp(tp, self.current.t, self.current.s))
        if abs(s_plan - s_meas) > self.REPLAN_SYNC_TOL:
            return s_meas, v_meas
        lo, hi = sorted((s_meas, s_plan))
        for l in self.lights.values():
            s_l = self._next_occurrence(l['s']) - self.cfg.car_front
            if lo <= s_l <= hi:
                return s_meas, v_meas
        return s_plan, self.current.speed_at(tp)

    def _solve_worker(self, s0, v0, near, light_snap, side_snap, t0):
        try:
            p = plan(s0, v0, s0 + 50.0, near, self.cfg,
                     speed_limit=self.path.speed_limit)
            solve_ms = 1000.0 * (time.monotonic() - t0)
            with self._plan_lock:
                self._pending_result = (p, t0, s0, near, light_snap, side_snap, solve_ms)
        finally:
            self._planning = False

    def _apply_pending_plan(self):
        with self._plan_lock:
            res = self._pending_result
            self._pending_result = None
        if res is None:
            return
        p, t0, s0, near, light_snap, side_snap, solve_ms = res

        if p is None:
            self.get_logger().warn("No new plan found, keeping the previous one")
        else:
            self.current, self.plan_t0 = p, t0
            xs, ys = self.path.xy(p.s[::4])
            self.path_viz.publish_path(list(map(float, xs)), list(map(float, ys)))

        if near:
            nxt = min(near, key=lambda l: l.s)
            st, left = light_snap[nxt.name]
            msg = (f"side {side_snap} | next {nxt.name} in {nxt.s - s0:4.1f} m: "
                   f"{st} ({left:.1f}s left)")
            if p is not None:
                msg += f" -> cross at t+{p.cross_times[near.index(nxt)]:.1f}s"
        else:
            msg = f"side {side_snap} | no light within {self.LOOKAHEAD_LIGHTS:.0f} m -> cruise"
        msg += (f" | solve {solve_ms:.0f} ms"
                f" | safety net {'ON' if self.guard_active else 'off'}"
                f" | violations {self.violations}")
        self.pub_status.publish(String(data=msg))
        self.get_logger().info(msg, throttle_duration_sec=2.0)

    # -------------------------------------------------------- control -----

    def control_loop(self):
        self._apply_pending_plan()
        if self.segment_start is None:
            return
        state = self.localizer.get_state()
        x, y, _, v = state
        position = np.array([x, y], dtype=float)

        # 1. Pure Pursuit active-side progress & 0.55 m corner switch (as in pure_pursuit.py)
        progress = self.progress_along_segment(position)
        switch_distance = min(self.WAYPOINT_SWITCH_DISTANCE, self.segment_length / 2.0)
        if self.segment_length - progress <= switch_distance:
            prev_goal = self.goal
            self.update_goal()
            self.update_traj(*prev_goal)
            progress = self.progress_along_segment(position)

        if self.segment_length == 0.0:
            steering = 0.0
        else:
            lookahead = self.controller.Lfc + self.controller.k * v
            target_distance = min(progress + lookahead, self.segment_length)
            target = self.segment_start + target_distance * self.segment_direction
            steering = self.controller.compute_steering(state, target=target)

        # 2. Continuous 1D perimeter coordinate s_car across all 4 sides
        if self.in_lead_in:
            s_raw = -(self.segment_length - progress)
        else:
            s_raw = self.path.project_on_side(
                x, y, self.side_idx, self.lap_count, self.WAYPOINT_SWITCH_DISTANCE)
        self.s_car = s_raw if self.s_car is None else max(self.s_car, s_raw)

        # 3. Longitudinal MPC speed reference + schedule correction
        if self.current is None or not self._lights_ok():
            # no plan or light data: slow down gently instead of slamming to 0
            v_plan = 0.0
            v_cmd = max(0.0, self.v_cmd_prev - self.GUARD_DECEL * self.CONTROL_DT)
        else:
            tp = time.monotonic() - self.plan_t0
            v_plan = self.current.speed_at(tp)
            s_plan = float(np.interp(tp, self.current.t, self.current.s))
            v_ref = float(np.clip(
                v_plan + self.S_CORRECTION_GAIN * (s_plan - self.s_car),
                0.0, self.cfg.v_max))
            v_cmd = 0.0 if (v_plan < 0.02 and v_ref < 0.03) else v_ref

        # 4. Stop-line safety net (independent of the MPC)
        v_cmd = self._safety_net(v, v_cmd)

        # 5. LiDAR obstacle safety lock override
        if self.safety_lock:
            steering = 0.0
            v_cmd = 0.0
        self.v_cmd_prev = v_cmd

        self.actuation.send_control(steering, v_cmd if self.is_sim else -v_cmd)

        # 6. Traffic-light violation monitor (counts each entry on red once)
        on_red = False
        for name, l in self.lights.items():
            d = (self.s_car - l['s']) % self.path.length
            on_light = d <= self.cfg.car_rear or d >= self.path.length - self.cfg.car_front
            red_now = on_light and l['state'] not in (None, 'Gr')
            if red_now and not self._on_red_prev[name]:
                self.violations += 1
                self.get_logger().error(f"Car entered {name} while it is {l['state']}!")
            self._on_red_prev[name] = red_now
            on_red = on_red or red_now

        self.pub_on_red.publish(Bool(data=on_red))
        self.pub_v_plan.publish(Float32(data=float(v_plan)))
        self.pub_v_cmd.publish(Float32(data=float(v_cmd)))
        self.pub_v_act.publish(Float32(data=float(v)))

    def _safety_net(self, v, v_cmd):
        """Independent of the MPC (adapted from eco_drive_planner, c2684fa).

        If the next light is not green when the car would reach its stop point,
        or the car could not clear it before green ends, cap the speed so the
        car can still stop before the light: v <= sqrt(2 * decel * distance).
        Once the front bumper reaches the light the car is committed and clears it.
        """
        self.guard_active = False
        if not self._lights_ok() or self.s_car is None:
            return v_cmd
        cap = None
        for l in self.lights.values():
            s_l = self._next_occurrence(l['s'])
            d_stop = s_l - self.cfg.car_front - self.cfg.stop_gap - self.s_car
            # Committed only once the front bumper reaches the light. Braking
            # lag can overshoot the stop line by a few cm; until the bumper is
            # at the light the cap stays (0 past the stop line), so the car
            # holds instead of rolling into a red light.
            if d_stop < -self.cfg.stop_gap or d_stop > self.GUARD_DISTANCE:
                continue
            g0, g1 = green_windows(l['state'], l['time_left'])[0]
            t_reach = max(d_stop, 0.0) / max(v, 0.05)
            d_clear = s_l + self.cfg.car_rear - self.s_car
            t_clear = _time_to_cover(d_clear, v, self.cfg.a_max, self.cfg.v_max)
            if not (g0 <= t_reach and t_clear <= g1):
                c = math.sqrt(2.0 * self.GUARD_DECEL * max(d_stop, 0.0))
                cap = c if cap is None else min(cap, c)
        if cap is None:
            return v_cmd
        self.guard_active = v_cmd > cap
        return min(v_cmd, cap)

    def publish_lap(self):
        msg = Path()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        closed = self._points + [self._points[0]]
        for x, y in closed:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x, ps.pose.position.y = float(x), float(y)
            msg.poses.append(ps)
        self.pub_lap.publish(msg)


def _time_to_cover(d, v0, a, vmax):
    """Time to drive d metres starting at v0, accelerating at a up to vmax."""
    if d <= 0:
        return 0.0
    v0 = min(max(v0, 0.0), vmax)
    t_acc = (vmax - v0) / a
    d_acc = v0 * t_acc + 0.5 * a * t_acc ** 2
    if d <= d_acc:
        return (-v0 + math.sqrt(v0 ** 2 + 2 * a * d)) / a
    return t_acc + (d - d_acc) / vmax


if __name__ == '__main__':
    eco_drive.main()
