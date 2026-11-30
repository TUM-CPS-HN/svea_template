#! /usr/bin/env python3
"""Eco-drive node: drive the lap, passing every traffic light only on green.

What it does, every control step (20 Hz):
  1. reads the car's position/speed (localization)
  2. works out how far along the lap the car is (s)
  3. looks up the planned speed for "now" and sends it, together with a
     pure-pursuit steering command towards a point a bit ahead on the lap

Every second it re-plans (eco_planner.plan) from the car's real state and the
lights' real '/<name>/state' + '/<name>/time_left'.

Topics for Foxglove (inside the car's namespace, e.g. /svea_a/...):
  eco_drive/v_plan     planned speed now [m/s]
  eco_drive/v_cmd      speed actually commanded [m/s]
  eco_drive/v_actual   measured speed [m/s]
  eco_drive/status     text: next light, its state, what the plan does
  eco_drive/on_red     True if any part of the car is on a light that isn't green
  eco_drive/lap_path   the lap the car follows (rounded corners)
  path_plan            where the car plans to be over the next seconds
"""

import math
import multiprocessing as mp
import time

import numpy as np
from rclpy.qos import QoSProfile, QoSDurabilityPolicy
from std_msgs.msg import String, Float32, Bool
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped

from custom_svea_core import rosonic as rx
from custom_svea_core.interfaces import ActuationInterface, LocalizationInterface, ShowPath
from custom_svea_core.controllers.pure_pursuit import PurePursuitController
from custom_svea_examples.eco_planner import (
    Light, PlannerConfig, green_windows, planner_worker)
from custom_svea_examples.lap_path import LapPath


class eco_drive(rx.Node):

    CONTROL_DT = 0.05          # [s]
    REPLAN_DT = 1.0            # [s]
    LOOKAHEAD_LIGHTS = 15.0    # [m] plan for lights closer than this
    S_CORRECTION_GAIN = 0.5    # catch up / fall back to stay on schedule
    # speed feedback: the car (and the simulator) only reaches ~80% of the
    # commanded speed, so we push the command until the MEASURED speed matches
    KP_SPEED = 0.8
    KI_SPEED = 1.0
    MAX_CMD = 1.4              # [m/s] command may exceed v_max to reach it
    GUARD_DISTANCE = 6.0       # [m] safety net looks at lights this close
    GUARD_DECEL = 0.8          # [m/s^2] braking the safety net plans with

    points = rx.Parameter([-0.38, 0.96, 15.0, -2.69, 18.13, 10.64, 3.22, 14.32])
    light_names = rx.Parameter(['light_a'])
    light_positions = rx.Parameter([3.34, 0.90])    # x, y per light
    is_sim = rx.Parameter(True)
    w_time = rx.Parameter(0.01)

    actuation = ActuationInterface()
    localizer = LocalizationInterface()
    path_viz = ShowPath()

    def on_startup(self):
        self.cfg = PlannerConfig(horizon=30.0, w_time=float(self.w_time),
                                 stop_at_goal=False)
        self.path = LapPath(np.array(self.points).reshape(-1, 2).tolist(),
                            corner_radius=0.8, v_max=self.cfg.v_max, a_lat_max=0.5)
        self.controller = PurePursuitController()

        # planner runs in its own process so control never waits for it
        self._conn, child = mp.get_context('spawn').Pipe()
        self._worker = mp.get_context('spawn').Process(
            target=planner_worker, daemon=True,
            args=(child, self.cfg, np.array(self.points).reshape(-1, 2).tolist(), 0.8, 0.5))
        self._worker.start()
        self._job_id, self._job_t0, self._busy = 0, {}, False
        self.guard_active = False

        # lights: position along the lap + latest state from their topics
        pos = np.array(self.light_positions, dtype=float).reshape(-1, 2)
        self.lights = {}
        for name, (x, y) in zip(self.light_names, pos):
            self.lights[name] = dict(s=self.path.project(x, y), state=None,
                                     time_left=None, stamp=0.0)
            self.create_subscription(String, f'/{name}/state',
                                     lambda m, n=name: self._on_state(n, m), 10)
            self.create_subscription(Float32, f'/{name}/time_left',
                                     lambda m, n=name: self._on_left(n, m), 10)
            self.get_logger().info(f"{name} at s = {self.lights[name]['s']:.1f} m on the lap")

        self.s_car = None          # unwrapped arc length (keeps growing every lap)
        self.current = None        # current Plan
        self.plan_t0 = 0.0
        self.violations = 0
        self.speed_integral = 0.0

        pub = lambda typ, top, q=10: self.create_publisher(typ, f'~/{top}', q)
        self.pub_v_plan = pub(Float32, 'v_plan')
        self.pub_v_cmd = pub(Float32, 'v_cmd')
        self.pub_v_act = pub(Float32, 'v_actual')
        self.pub_status = pub(String, 'status')
        self.pub_on_red = pub(Bool, 'on_red')
        latched = QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_lap = pub(Path, 'lap_path', latched)

        self.have_odom = False
        self.localizer.add_callback(self._on_odom)

        self.actuation.enable_difflock()
        self.create_timer(self.CONTROL_DT, self.control_loop)
        self.create_timer(self.REPLAN_DT, self.replan)
        self.create_timer(2.0, self.publish_lap)
        self.get_logger().info(f"Lap length {self.path.length:.1f} m. Waiting for lights...")

    def _on_odom(self, _msg):
        self.have_odom = True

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
        """Light position (unwrapped) the car meets next, ahead of its bumper."""
        L = self.path.length
        k = math.ceil((self.s_car + self.cfg.car_front + 1e-3 - s_light) / L)
        return s_light + k * L

    # ------------------------------------------------------- position -----

    def _update_s(self, x, y):
        if self.s_car is None:
            self.s_car = self.path.project(x, y)
            return
        cand = np.arange(self.s_car - 0.5, self.s_car + 1.5, 0.01)
        px, py = self.path.xy(cand)
        self.s_car = float(cand[np.argmin((px - x) ** 2 + (py - y) ** 2)])

    # ------------------------------------------------------- planning -----

    def replan(self):
        if self.s_car is None or not self._lights_ok():
            return
        x, y, yaw, v = self.localizer.get_state()
        near = []
        for name, l in self.lights.items():
            s_l = self._next_occurrence(l['s'])
            if s_l - self.s_car <= self.LOOKAHEAD_LIGHTS:
                near.append(Light(s_l, green_windows(l['state'], l['time_left']), name))

        if self._busy:
            return                 # previous plan still being computed
        self._job_id += 1
        self._job_t0[self._job_id] = time.monotonic()
        self._conn.send((self._job_id, self.s_car, max(0.0, v), self.s_car + 50.0,
                         [(l.s, l.windows, l.name) for l in near]))
        self._busy = True
        self._last_near = near

    def _collect_plan(self):
        """Pick up a finished plan from the planner process, if any."""
        if not self._conn.poll():
            return
        job_id, p = self._conn.recv()
        self._busy = False
        t0 = self._job_t0.pop(job_id, time.monotonic())
        solve_ms = 1000 * (time.monotonic() - t0)
        near = self._last_near
        if p is None:
            self.get_logger().warn("No new plan found, keeping the previous one")
        else:
            # the plan starts from the state measured at t0 (before solving)
            self.current, self.plan_t0 = p, t0
            xs, ys = self.path.xy(p.s[::4])
            self.path_viz.publish_path(list(map(float, xs)), list(map(float, ys)))

        # human-readable status
        if near:
            nxt = min(near, key=lambda l: l.s)
            st = self.lights[nxt.name]
            msg = (f"next {nxt.name} in {nxt.s - self.s_car:4.1f} m: {st['state']} "
                   f"({st['time_left']:.1f}s left)")
            if p is not None and p.cross_times:
                msg += f" -> cross at t+{p.cross_times[0]:.1f}s"   # plan sorts lights by distance
        else:
            msg = "no light within 15 m -> cruise"
        msg += (f" | solve {solve_ms:.0f} ms | safety net {'ON' if self.guard_active else 'off'}"
                f" | violations {self.violations}")
        self.pub_status.publish(String(data=msg))
        self.get_logger().info(msg, throttle_duration_sec=2.0)

    # -------------------------------------------------------- control -----

    def control_loop(self):
        if not self.have_odom:
            return
        self._collect_plan()
        state = self.localizer.get_state()
        x, y, yaw, v = state
        self._update_s(x, y)

        # planned speed (+ small correction to stay on schedule)
        if self.current is None or not self._lights_ok():
            v_plan = v_cmd = 0.0
            self.speed_integral = 0.0
        else:
            tp = time.monotonic() - self.plan_t0
            v_plan = self.current.speed_at(tp)
            s_plan = float(np.interp(tp, self.current.t, self.current.s))
            # speed we want now: plan + catch up if behind schedule
            v_ref = float(np.clip(v_plan + self.S_CORRECTION_GAIN * (s_plan - self.s_car),
                                  0.0, self.cfg.v_max))
            if v_ref < 0.02:                     # plan says stand still
                v_cmd, self.speed_integral = 0.0, 0.0
            else:                                # PI loop on measured speed
                err = v_ref - v
                self.speed_integral = float(np.clip(
                    self.speed_integral + err * self.CONTROL_DT, -0.5, 0.5))
                v_cmd = v_ref + self.KP_SPEED * err + self.KI_SPEED * self.speed_integral
                v_cmd = float(np.clip(v_cmd, 0.0, self.MAX_CMD))

        v_cmd = self._safety_net(v, v_cmd)

        # steering: pure pursuit towards a point ahead on the lap
        lf = self.controller.Lfc + self.controller.k * v
        target = tuple(float(c) for c in self.path.xy(self.s_car + lf))
        steering = self.controller.compute_steering(state, target=target)

        self.actuation.send_control(steering, v_cmd if self.is_sim else -v_cmd)

        # safety monitor: any part of the car on a light that isn't green?
        on_red = False
        for name, l in self.lights.items():
            d = (self.s_car - l['s']) % self.path.length       # car centre past light
            on_light = d <= self.cfg.car_rear or d >= self.path.length - self.cfg.car_front
            if on_light and l['state'] not in (None, 'Gr'):
                on_red = True
                self.violations += 1
                self.get_logger().error(f"Car is on {name} while it is {l['state']}!",
                                        throttle_duration_sec=1.0)

        self.pub_on_red.publish(Bool(data=on_red))
        self.pub_v_plan.publish(Float32(data=float(v_plan)))
        self.pub_v_cmd.publish(Float32(data=float(v_cmd)))
        self.pub_v_act.publish(Float32(data=float(v)))

    def _safety_net(self, v, v_cmd):
        """Independent of the planner: if the next light is not green and will
        not be green by the time the car gets there, limit speed so the car can
        still stop before it. Once the car is past its stop point it is
        committed and should clear the light."""
        if not self._lights_ok():
            return v_cmd
        cap = None
        for l in self.lights.values():
            s_l = self._next_occurrence(l['s'])
            d_stop = s_l - self.cfg.car_front - self.cfg.stop_gap - self.s_car
            if d_stop < -0.05 or d_stop > self.GUARD_DISTANCE:
                continue
            g0, g1 = green_windows(l['state'], l['time_left'])[0]
            vv = max(v, 0.05)
            t_reach = max(d_stop, 0.0) / vv
            # fastest the whole car could clear the light (full gas up to v_max)
            d_clear = s_l + self.cfg.car_rear - self.s_car
            t_clear = _time_to_cover(d_clear, v, self.cfg.a_max, self.cfg.v_max)
            green_on_arrival = g0 <= t_reach
            can_clear_in_time = t_clear <= g1
            if not (green_on_arrival and can_clear_in_time):
                c = math.sqrt(2 * self.GUARD_DECEL * max(d_stop, 0.0))
                cap = c if cap is None else min(cap, c)
        self.guard_active = cap is not None and v_cmd > cap
        return v_cmd if cap is None else min(v_cmd, cap)

    def publish_lap(self):
        msg = Path()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        for x, y in zip(self.path.x[::10], self.path.y[::10]):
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
