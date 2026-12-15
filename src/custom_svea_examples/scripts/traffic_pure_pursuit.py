#! /usr/bin/env python3

r"""Traffic-light-aware leader for SVEA (Tutorial 3, Task 2).

This is our own editable copy of scripts/pure_pursuit.py (as Tutorial 3
asks: copy first, then change the copy). The steering is untouched:
  - drive leg by leg between the `points`, switching to the next leg 0.55 m
    before its end (our Task 1 corner fix from Tutorial 1)
  - pure pursuit toward a point a look-ahead distance along the leg
  - the lidar safety lock still stops the car if something is too close

What is new is the SPEED. pure_pursuit.py drives at one constant speed and
ignores the lights. Here:
  1. we track how far along the lap we are (LapPath), so we know how far
     each light is
  2. TrafficLights (the same rule the follower uses in Task 3) may lower the
     speed to stop before a light that isn't green, or raise it to get off a
     light that is about to change
  3. a speed ramp keeps changes smooth, and a PI loop makes the car really
     reach the reference (the SVEA only does ~79% of the command)
Steps 1-3 live in custom_svea_examples/leader_speed.py (no ROS, tested in
tests/test_leader_speed.py).

Run it as the leader of the two-car scenario:
    ros2 launch custom_svea_examples acc.launch.py task:=2

Topics it publishes (inside the leader's namespace, e.g. /svea_a/...):
    traffic_pure_pursuit/v_ref, v_cmd, v_actual   speeds [m/s]
    traffic_pure_pursuit/mode                     "drive", "stop for light", ...
    traffic_pure_pursuit/status                   one human-readable line
    traffic_pure_pursuit/on_red                   True while on a light that isn't green
    traffic_pure_pursuit/car_marker               a box showing the car
"""

import math
import time

import numpy as np
from geometry_msgs.msg import Point
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Float32, String
from visualization_msgs.msg import Marker

from custom_svea_core.interfaces import LocalizationInterface
from custom_svea_core.controllers.pure_pursuit import PurePursuitController
from custom_svea_core.interfaces import ActuationInterface, ShowMarker, ShowPath
from custom_svea_core import rosonic as rx

# NEW: our ROS-free speed logic and light rule
from custom_svea_examples.acc import SpeedPI
from custom_svea_examples.lap_path import LapPath
from custom_svea_examples.leader_speed import LeaderSpeed
from custom_svea_examples.traffic_rules import CarSize, TrafficLights


class traffic_pure_pursuit(rx.Node):

    DELTA_TIME = 0.05                  # [s] 20 Hz (pure_pursuit.py: 10 Hz). Faster
                                       #     means it stops closer to the line.
    TRAJ_LEN = 20
    WAYPOINT_SWITCH_DISTANCE = 0.55    # [m] remaining along the active leg
    CORNER_RADIUS = 0.8                # [m] of the LapPath used to MEASURE position
    STATUS_EVERY = 0.5                 # [s]

    points = rx.Parameter([-2.3, -7.1, 10.5, 11.7, 5.7, 15.0, -7.0, -4.0])
    target_velocity = rx.Parameter(0.5)    # [m/s] cruise speed (same meaning as pure_pursuit.py)
    is_sim = rx.Parameter(True)

    # NEW: speed limits
    max_velocity = rx.Parameter(1.0)       # [m/s] also the top speed when clearing a light
    max_accel = rx.Parameter(0.4)          # [m/s^2]
    max_decel = rx.Parameter(0.8)          # [m/s^2] normal braking
    emergency_decel = rx.Parameter(2.0)    # [m/s^2] only when a light demands it
    reaction_time = rx.Parameter(0.3)      # [s] margin in the stopping distance

    # NEW: traffic lights
    obey_lights = rx.Parameter(True)       # False = drive like the stock pure_pursuit.py
    light_names = rx.Parameter(['light_a'])
    light_positions = rx.Parameter([3.34, 0.90])   # x, y per light, flat list

    # CHANGED: the lidar topic is now relative ('scan' -> /svea_a/scan in the
    # simulation, /self/scan on the real car) instead of hard-coded
    scan_topic = rx.Parameter('scan')

    # Interfaces

    actuation = ActuationInterface()
    localizer = LocalizationInterface()

    goal_marker = ShowMarker()             # for goal visualization
    car_marker = ShowMarker()              # NEW: box showing the car
    path = ShowPath()                      # for path visualization

    def on_startup(self):
        """Set up the controller and wait for the first localized position."""
        # Convert parameter to numerical list
        self._points = np.array(self.points).reshape(-1, 2).tolist()

        self.controller = PurePursuitController()
        self.controller.target_velocity = self.target_velocity

        self.curr = 0
        self.goal = self._points[self.curr]
        self.segment_start = None
        self.localizer.add_callback(self.initialize_route)
        self.actuation.enable_difflock()

        # safety lock parameters (unchanged from pure_pursuit.py)
        self.safety_lock = False
        self.k_th = 0.15
        self.k_v = 0.35
        self.c = 0.2
        self.points_limit = 5

        self.scan_subscriber = self.create_subscription(
            LaserScan, self.scan_topic, self.lidar_callback, 1)
        self.safe_zone_pub = self.create_publisher(Marker, '~/safe_zone', 10)

        # ---- NEW: light-aware speed --------------------------------------
        # The lap with rounded corners, only used to MEASURE how far along
        # the lap we are (the steering still follows the legs as before).
        self.lap = LapPath(self._points, corner_radius=self.CORNER_RADIUS,
                           v_max=float(self.max_velocity))
        car = CarSize(v_max=float(self.max_velocity), a_max=float(self.max_accel))
        # always listen to the lights (to monitor them); obey them only if asked
        self.lights = TrafficLights(self.lap, list(self.light_names), list(self.light_positions),
                                    car, decel=float(self.max_decel),
                                    v_boost=float(self.max_velocity),
                                    reaction_time=float(self.reaction_time))
        for name in self.lights.lights:
            self.create_subscription(String, f'/{name}/state',
                                     lambda m, n=name: self.lights.update_state(n, m.data, time.monotonic()), 10)
            self.create_subscription(Float32, f'/{name}/time_left',
                                     lambda m, n=name: self.lights.update_time_left(n, m.data, time.monotonic()), 10)
        self.speed = LeaderSpeed(self.lap, float(self.target_velocity),
                                 self.lights if self.obey_lights else None,
                                 max_velocity=float(self.max_velocity),
                                 max_accel=float(self.max_accel),
                                 max_decel=float(self.max_decel),
                                 emergency_decel=float(self.emergency_decel))
        self.speed_pi = SpeedPI()          # reference -> command (car reaches ~79%)

        pub = lambda typ, name: self.create_publisher(typ, f'~/{name}', 10)
        self.pub = {n: pub(Float32, n) for n in ['v_ref', 'v_cmd', 'v_actual']}
        self.pub_mode = pub(String, 'mode')
        self.pub_status = pub(String, 'status')
        self.pub_on_red = pub(Bool, 'on_red')
        self._last_loop, self._last_status = None, 0.0
        self._on_red_before, self.violations, self.red_violations = False, 0, 0
        self._out = {}

        self.create_timer(self.DELTA_TIME, self.loop)
        self.get_logger().info(
            f"Leader: {float(self.target_velocity):.2f} m/s, lights "
            f"{'obeyed' if self.obey_lights else 'ignored'}: {list(self.light_names)}")

    def initialize_route(self, odometry):
        if self.segment_start is None:
            x, y, _, _ = self.localizer.get_state(odometry)
            self.goal_marker.place([*self.goal, 0.5], color='blue')
            self.update_traj(x, y)

    def lidar_callback(self, msg):
        """Unchanged from pure_pursuit.py: lock if too many lidar points are
        inside a speed-dependent zone in front of the car."""
        state = self.localizer.get_state()
        x, y, yaw, vel = state
        ranges = np.array(msg.ranges)
        angles = msg.angle_min + (np.arange(len(ranges)) * msg.angle_increment)
        thresholds = (1 - (np.abs(angles) / msg.angle_max)) * (self.k_th + self.k_v * vel) + self.c

        condition_met = ranges < thresholds
        count = np.sum(condition_met)
        if self.safety_lock and count == 0:
            self.get_logger().info("Safety lock deactivated.")
            self.safety_lock = False
        elif not self.safety_lock and count > self.points_limit:
            self.get_logger().info("Safety lock activated.")
            self.safety_lock = True

        # --- Draw the Safe Zone in Foxglove ---
        marker = Marker()
        marker.header.frame_id = msg.header.frame_id  # Ties the drawing to the LiDAR's position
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
        for px, py in zip(thresholds * np.cos(angles), thresholds * np.sin(angles)):
            marker.points.append(Point(x=float(px), y=float(py), z=0.0))
        self.safe_zone_pub.publish(marker)

    def loop(self):
        """Track a continuous target on the active waypoint leg."""
        if self.segment_start is None:
            return

        now = time.monotonic()
        dt = self.DELTA_TIME if self._last_loop is None else min(max(now - self._last_loop, 1e-3), 0.2)
        self._last_loop = now

        state = self.localizer.get_state()
        x, y, yaw, vel = state
        position = np.array([x, y])
        progress = self.progress_along_segment(position)

        # Steering: exactly as pure_pursuit.py (switch legs by distance along the route)
        switch_distance = min(self.WAYPOINT_SWITCH_DISTANCE, self.segment_length / 2)
        if self.segment_length - progress <= switch_distance:
            prev_goal = self.goal
            self.update_goal()
            self.update_traj(*prev_goal)
            progress = self.progress_along_segment(position)

        if self.segment_length == 0.0:
            steering = 0.0
        else:
            lookahead = self.controller.Lfc + self.controller.k * vel
            target_distance = min(progress + lookahead, self.segment_length)
            target = self.segment_start + target_distance * self.segment_direction
            steering = self.controller.compute_steering(state, target=target)

        # NEW speed: cruise speed, limited by the lights, smoothed, then the
        # speed loop (instead of PurePursuitController.compute_velocity)
        self._out = self.speed.step(x, y, vel, now, dt)
        velocity = self.speed_pi.step(self._out['v_ref'], vel, dt)

        if self.safety_lock:
            steering = 0.0
            velocity = 0.0
        if self.is_sim:
            self.actuation.send_control(steering, velocity)
        else:
            self.actuation.send_control(steering, -1 * velocity)  # Invert velocity for real-world operation

        self.watch_lights()
        self.publish(vel, velocity, now)
        self.place_car_marker(x, y, yaw)

    # ---- NEW: monitoring and visualisation ---------------------------------

    def watch_lights(self):
        """Is any part of the car on a light that isn't green? Count each
        time we drive ONTO such a light."""
        bad = self.lights.violations(self.speed.s, strict=True) if self.speed.s is not None else []
        on_red = bool(bad)
        if on_red and not self._on_red_before:
            self.violations += 1
            if any(state == 'Rd' for _, state in bad):
                self.red_violations += 1
            self.get_logger().error(f"Leader is on {bad} (not green)!")
        self._on_red_before = on_red
        self.pub_on_red.publish(Bool(data=on_red))

    def publish(self, vel, velocity, now):
        self.pub['v_ref'].publish(Float32(data=float(self._out['v_ref'])))
        self.pub['v_cmd'].publish(Float32(data=float(velocity)))
        self.pub['v_actual'].publish(Float32(data=float(vel)))
        mode = 'safety lock (lidar)' if self.safety_lock else self._out['mode']
        self.pub_mode.publish(String(data=mode))
        if now - self._last_status < self.STATUS_EVERY:
            return
        self._last_status = now
        msg = f"{mode} | {vel:.2f} m/s"
        nxt = self.lights.next_light(self.speed.s, now)
        if nxt is not None:
            name, d, state, left = nxt
            msg += f" | next {name} in {d:.1f} m: {state} ({left:.1f} s)"
        msg += f" | entered non-green lights: {self.violations} (red: {self.red_violations})"
        self.pub_status.publish(String(data=msg))
        self.get_logger().info(msg, throttle_duration_sec=2.0)

    def place_car_marker(self, x, y, yaw):
        """A grey box where the car is (centre 0.1 m ahead of base_link)."""
        cx, cy = x + 0.1 * math.cos(yaw), y + 0.1 * math.sin(yaw)
        quat = [0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]
        self.car_marker.place([cx, cy, 0.1], quat, color='dimgray',
                              shape=Marker.CUBE, scale=[0.7, 0.3, 0.2])

    # ---- unchanged from pure_pursuit.py ------------------------------------

    def update_goal(self):
        """Next waypoint (wrapping around to the first)."""
        self.curr += 1
        self.curr %= len(self._points)
        self.goal = self._points[self.curr]
        self.goal_marker.place([*self.goal, 0.5], color='blue')

    def progress_along_segment(self, position):
        return max(0.0, float((position - self.segment_start) @ self.segment_direction))

    def update_traj(self, x, y):
        """Set the active leg and publish samples of it for visualization."""
        start = np.array([x, y])
        displacement = np.asarray(self.goal) - start
        self.segment_length = float(np.linalg.norm(displacement))
        self.segment_direction = displacement
        if self.segment_length:
            self.segment_direction = displacement / self.segment_length
        self.segment_start = start

        xs = np.linspace(x, self.goal[0], self.TRAJ_LEN)
        ys = np.linspace(y, self.goal[1], self.TRAJ_LEN)
        self.path.publish_path(xs, ys)


if __name__ == '__main__':
    traffic_pure_pursuit.main()
