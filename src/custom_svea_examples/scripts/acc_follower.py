#! /usr/bin/env python3

r"""ACC follower for SVEA (Tutorial 3, Tasks 1 and 3).

This started as the starter file `svea_examples/scripts/acc_follower.py`. The
TODOs are now filled in:

  1. Receive the leader's state      -> rx.Subscriber on `leader_odom_topic`
  2. Implement compute_acc_velocity  -> custom_svea_examples/acc.py
                                        (the ACC law, the collision limit,
                                        the leader timeout, smoothing)
  3. Wire it into the loop           -> loop() below

Task 3 adds: obey the traffic lights ON ITS OWN (obey_lights:=true). The
light rule wins over the spacing law, so the follower never runs a red light
just because the leader made it through.

Why is the real logic in acc.py and not here? So it can be tested without
ROS (tests/test_acc*.py) and simulated quickly (scripts/acc_sim.py). This
file only does the ROS part: read topics, call the logic, send commands,
publish things to look at in Foxglove.

Run it (two cars, see launch/acc.launch.py):
    ros2 launch custom_svea_examples acc.launch.py task:=1   # Task 1
    ros2 launch custom_svea_examples acc.launch.py task:=3   # Task 3

Topics it publishes (inside the follower's namespace, e.g. /svea_b/...):
    acc_follower/gap          free road to the leader's rear bumper [m]
    acc_follower/desired_gap  gap the ACC law wants at the current speed [m]
    acc_follower/v_ref        speed reference after all limits [m/s]
    acc_follower/v_cmd        command actually sent (after the speed loop) [m/s]
    acc_follower/v_actual     measured speed [m/s]
    acc_follower/v_leader     the leader's speed [m/s]
    acc_follower/mode         what decides the speed now ("follow", "cruise", ...)
    acc_follower/status       one human-readable line with everything
    acc_follower/on_red       True while any part of the car is on a light that isn't green
    acc_follower/car          a box marker showing the car
    acc_follower/lap_path     the lap the car follows
"""

import math
import time

import numpy as np
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Bool, Float32, String
from visualization_msgs.msg import Marker
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, qos_profile_sensor_data

from custom_svea_core.interfaces import LocalizationInterface, ActuationInterface, ShowMarker
from custom_svea_core.controllers.pure_pursuit import PurePursuitController
from custom_svea_core import rosonic as rx

# Our own ROS-free modules (custom_svea_examples/*.py)
from custom_svea_examples.acc import AccFollower, AccParams, SpeedPI
from custom_svea_examples.lap_path import LapPath
from custom_svea_examples.traffic_rules import CarSize, TrafficLights


class acc_follower(rx.Node):

    DELTA_TIME = 0.05       # [s] control period: 20 Hz (the starter used 10 Hz;
                            #     faster = reacts sooner to the leader braking)
    CORNER_RADIUS = 0.8     # [m] rounded corners of the lap (same as Tutorial 2)
    A_LAT_MAX = 0.5         # [m/s^2] sideways grip -> corner speed limit
    STATUS_EVERY = 0.5      # [s] how often the status line is published

    # ------------------------------------------------------------------
    # Parameters (all can be set from the launch file)
    # ------------------------------------------------------------------

    # Path: must be the SAME list as the leader's, so both drive the same loop
    points = rx.Parameter([-0.38, 0.96, 15.0, -2.69, 18.13, 10.64, 3.22, 14.32])
    is_sim = rx.Parameter(True)

    # Where the leader's odometry comes from. An absolute name (starting with
    # '/') is NOT put inside our own namespace, so '/svea_a/odometry/local'
    # really is the leader's topic even though we run inside /svea_b.
    leader_odom_topic = rx.Parameter('/svea_a/odometry/local')

    # --- ACC parameters: one per field of acc.AccParams, same names ---------
    # (see acc.py for what each one does and why its default was chosen)
    cruise_velocity = rx.Parameter(0.6)      # [m/s] speed when nobody is close ahead
    max_velocity = rx.Parameter(1.0)         # [m/s] absolute top speed
    max_accel = rx.Parameter(0.4)            # [m/s^2] comfortable speed-up
    max_decel = rx.Parameter(0.8)            # [m/s^2] comfortable braking
    leader_timeout = rx.Parameter(1.0)       # [s] leader silent this long = lost
    standstill_gap = rx.Parameter(0.6)       # [m] gap when both stand still (d0)
    time_headway = rx.Parameter(1.0)         # [s] extra gap per m/s of speed (h)
    k_gap = rx.Parameter(0.5)                # [1/s] gap-error gain
    k_rel = rx.Parameter(1.0)                # [-] relative-speed gain
    max_closing_speed = rx.Parameter(0.3)    # [m/s] max speed above the leader's when closing a gap
    min_gap = rx.Parameter(0.3)              # [m] must always be able to stop this far back
    reaction_time = rx.Parameter(0.3)        # [s] delay before braking really starts
    leader_max_decel = rx.Parameter(2.0)     # [m/s^2] worst-case braking of the leader
    emergency_decel = rx.Parameter(2.0)      # [m/s^2] only to avoid a crash or a red light
    timeout_velocity = rx.Parameter(0.0)     # [m/s] speed while the leader is lost (0 = stop)

    # --- traffic lights (Task 3) ------------------------------------------------
    use_lights = rx.Parameter(False)         # subscribe to the lights (and monitor them)
    obey_lights = rx.Parameter(False)        # True = Task 3: the lights limit our speed
    light_names = rx.Parameter(['light_a'])  # each publishes /<name>/state and /<name>/time_left
    light_positions = rx.Parameter([3.34, 0.90])   # x, y of each light, flat list

    # ------------------------------------------------------------------
    # Interfaces
    # ------------------------------------------------------------------

    actuation = ActuationInterface()         # sends steering + speed to the car
    localizer = LocalizationInterface()      # OUR OWN odometry (/svea_b/odometry/local)
    car_marker = ShowMarker()                # box showing the car -> ~/car_marker

    # ------------------------------------------------------------------
    # TODO 1 (done): the leader's odometry
    # ------------------------------------------------------------------
    # LocalizationInterface always resolves to OUR vehicle's namespace, so it
    # can't see the leader. A plain subscriber on the leader's topic can.
    # BEST_EFFORT ("sensor data") QoS receives from both reliable and
    # best-effort publishers, so it works in sim and on the real car.
    leader_sub = rx.Subscriber(Odometry, leader_odom_topic, qos_profile=qos_profile_sensor_data)

    @leader_sub
    def _on_leader_odom(self, msg: Odometry) -> None:
        """Store the leader's position, speed and WHEN we heard from it
        (the "when" is what the leader timeout checks)."""
        # This subscriber is created BEFORE on_startup runs, and the TF
        # listener inside LocalizationInterface already spins the node in its
        # own thread. So the leader's odometry can arrive while on_startup is
        # still building self.acc. Seen in the ROS sim: an AttributeError
        # here killed the TF listener's thread. Until the ACC logic exists we
        # simply drop the message (the next one comes 25 ms later).
        acc = getattr(self, 'acc', None)
        if acc is None:
            return
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        v = msg.twist.twist.linear.x            # forward speed (body frame)
        acc.on_leader(x, y, v, time.monotonic())
        self._leader_msgs += 1

    # ------------------------------------------------------------------
    # Startup
    # ------------------------------------------------------------------

    def on_startup(self):
        """Build the lap, the ACC logic and the lights; start the loop."""
        waypoints = np.array(self.points).reshape(-1, 2).tolist()

        # The lap with rounded corners, measured in metres along it. Both the
        # gap to the leader and the distance to each light are measured along
        # this path, so they are right in corners too (straight-line distance
        # would be too short there).
        self.path = LapPath(waypoints, corner_radius=self.CORNER_RADIUS,
                            v_max=float(self.max_velocity), a_lat_max=self.A_LAT_MAX)

        # Copy every rx.Parameter into the ROS-free AccParams in one go: the
        # field names are identical. float() because a launch file may pass
        # an int (e.g. 1 instead of 1.0).
        params = AccParams(**{name: float(getattr(self, name)) for name in AccParams.names()})
        car = CarSize(v_max=params.max_velocity, a_max=params.max_accel)

        # Lights: subscribe if asked (Task 2 to watch, Task 3 to obey).
        self.lights = None
        if self.use_lights:
            self.lights = TrafficLights(self.path, list(self.light_names), list(self.light_positions),
                                        car, decel=params.max_decel, v_boost=params.max_velocity,
                                        reaction_time=params.reaction_time)
            for name in self.lights.lights:
                # one subscription per topic; `n=name` freezes the name for
                # each lambda (otherwise they'd all see the last name)
                self.create_subscription(String, f'/{name}/state',
                                         lambda m, n=name: self.lights.update_state(n, m.data, time.monotonic()), 10)
                self.create_subscription(Float32, f'/{name}/time_left',
                                         lambda m, n=name: self.lights.update_time_left(n, m.data, time.monotonic()), 10)

        # The ACC logic. It only gets the lights if it must OBEY them (Task 3);
        # in Task 2 we only watch them, to show the follower running reds.
        self._leader_msgs = 0                     # (before self.acc: the callback above uses both)
        self.acc = AccFollower(self.path, params, car, self.lights if self.obey_lights else None)
        self.speed_pi = SpeedPI()                 # reference -> command (car reaches ~79%)
        self.controller = PurePursuitController() # we only use its steering part

        # bookkeeping
        self._have_odom = False                   # wait for our own first odometry
        self._last_loop = None
        self._last_status = 0.0
        self._on_red_before = False
        self.violations = 0                       # times we ENTERED a light that wasn't green
        self.red_violations = 0                   # ... and of those, how many were red
        self._last = {}                           # last output of the ACC logic

        # publishers: '~/x' = inside this node's name, e.g. /svea_b/acc_follower/x
        pub = lambda typ, name, qos=10: self.create_publisher(typ, f'~/{name}', qos)
        self.pub = {name: pub(Float32, name) for name in
                    ['gap', 'desired_gap', 'v_ref', 'v_cmd', 'v_actual', 'v_leader']}
        self.pub_mode = pub(String, 'mode')
        self.pub_status = pub(String, 'status')
        self.pub_on_red = pub(Bool, 'on_red')
        # "latched": Foxglove gets the lap even if it connects later
        latched = QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_lap = pub(Path, 'lap_path', latched)

        self.localizer.add_callback(self._on_own_odom)
        self.actuation.enable_difflock()          # as in pure_pursuit.py
        self.create_timer(self.DELTA_TIME, self.loop)
        self.create_timer(2.0, self.publish_lap)
        self.get_logger().info(
            f"ACC follower: lap {self.path.length:.1f} m, leader on '{self.leader_odom_topic}', "
            f"lights: {'obey' if self.obey_lights else 'watch' if self.use_lights else 'off'}")

    def _on_own_odom(self, _msg):
        self._have_odom = True

    # ------------------------------------------------------------------
    # TODO 2 (done): the ACC control law
    # ------------------------------------------------------------------

    def compute_acc_velocity(self, state, now, dt) -> float:
        """Speed reference for this step [m/s].

        All the work happens in acc.AccFollower.step() (see acc.py):
          - gap and closing speed to the leader -> constant time-gap law
          - collision speed limit (can always stop min_gap behind the leader)
          - leader silent > leader_timeout -> assume it stopped, slow to timeout_velocity
          - Task 3: traffic-light limit, which wins over the spacing law
          - clipped to [0, max_velocity], rate-limited by max_accel / max_decel
        """
        x, y, yaw, v = state
        self._last = self.acc.step(x, y, v, now, dt)
        return self._last['v_ref']

    # ------------------------------------------------------------------
    # TODO 3 (done): the control loop
    # ------------------------------------------------------------------

    def loop(self):
        if not self._have_odom:
            return                                # no own position yet
        now = time.monotonic()
        # real time since the last step (timers jitter a little)
        dt = self.DELTA_TIME if self._last_loop is None else min(max(now - self._last_loop, 1e-3), 0.2)
        self._last_loop = now

        state = self.localizer.get_state()
        x, y, yaw, v = state

        # 1. speed: the one line that makes it "adaptive" ...
        v_ref = self.compute_acc_velocity(state, now, dt)
        # ... then the speed loop turns the reference into a command
        v_cmd = self.speed_pi.step(v_ref, v, dt)

        # 2. steering: pure pursuit toward a point a bit ahead on the lap
        target = self.acc.steer_target(v, self.controller.Lfc, self.controller.k)
        steering = self.controller.compute_steering(state, target=target)

        # 3. send. The real car drives forward with a negative command.
        self.actuation.send_control(steering, v_cmd if self.is_sim else -v_cmd)

        # 4. watch and show
        self.watch_lights()
        self.publish(v, v_cmd, now)
        self.place_car_marker(x, y, yaw)

    # ------------------------------------------------------------------
    # Monitoring and visualisation
    # ------------------------------------------------------------------

    def watch_lights(self):
        """Safety monitor: is any part of the car on a light that isn't green?
        Counts each time we drive ONTO such a light (not every 50 ms)."""
        on_red = False
        if self.lights is not None and self.acc.s is not None:
            bad = self.lights.violations(self.acc.s, strict=True)
            on_red = bool(bad)
            if on_red and not self._on_red_before:
                self.violations += 1
                if any(state == 'Rd' for _, state in bad):
                    self.red_violations += 1
                self.get_logger().error(f"Follower is on {bad} (not green)!")
        self._on_red_before = on_red
        self.pub_on_red.publish(Bool(data=on_red))

    def publish(self, v, v_cmd, now):
        out = self._last
        f = lambda x: float(x) if x is not None and math.isfinite(x) else float('nan')
        self.pub['gap'].publish(Float32(data=f(out.get('gap'))))
        self.pub['desired_gap'].publish(Float32(data=f(out.get('desired_gap'))))
        self.pub['v_ref'].publish(Float32(data=f(out.get('v_ref'))))
        self.pub['v_cmd'].publish(Float32(data=float(v_cmd)))
        self.pub['v_actual'].publish(Float32(data=float(v)))
        self.pub['v_leader'].publish(Float32(data=f(out.get('v_lead'))))
        self.pub_mode.publish(String(data=out.get('mode', '')))

        if now - self._last_status < self.STATUS_EVERY:
            return
        self._last_status = now
        msg = (f"{out.get('mode', '')} | gap {f(out.get('gap')):.2f} m "
               f"(want {f(out.get('desired_gap')):.2f}) | me {v:.2f} m/s, "
               f"leader {f(out.get('v_lead')):.2f} m/s")
        if self.lights is not None:
            nxt = self.lights.next_light(self.acc.s, now)
            if nxt is not None:
                name, d, state, left = nxt
                msg += f" | next {name} in {d:.1f} m: {state} ({left:.1f} s)"
            msg += f" | entered non-green lights: {self.violations} (red: {self.red_violations})"
        self.pub_status.publish(String(data=msg))
        self.get_logger().info(msg, throttle_duration_sec=2.0)

    def place_car_marker(self, x, y, yaw):
        """A blue box where the car is: base_link is 0.45 m behind the front
        bumper and 0.25 m ahead of the rear one, so the box centre is 0.1 m
        ahead of base_link."""
        cx, cy = x + 0.1 * math.cos(yaw), y + 0.1 * math.sin(yaw)
        quat = [0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]
        self.car_marker.place([cx, cy, 0.1], quat, color='royalblue',
                              shape=Marker.CUBE, scale=[0.7, 0.3, 0.2])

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


if __name__ == '__main__':
    acc_follower.main()
