"""
Author: Frank Jiang, Tobias Bolin
"""
from math import pi, isnan
import time
from typing import Optional

from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy, QoSHistoryPolicy
from enum import IntEnum
from .. import rosonic as rx
from mavros_msgs.msg import ManualControl
from nav_msgs.msg import Odometry


_ODOM_QOS = QoSProfile(
    reliability=QoSReliabilityPolicy.RELIABLE,
    durability=QoSDurabilityPolicy.VOLATILE,
    history=QoSHistoryPolicy.KEEP_LAST,
    depth=1,
)


class Controls(IntEnum):
    """Enum for control codes sent to the low-level interface."""
    STEERING = 0
    VELOCITY = 1


class ActuationInterface(rx.Field):
    r"""Interface object for sending actuation commands to the SVEA car's low-level
    controller.

    We implement the interface for two reasons:

    1. Our models typically expect steering angle `[rad]` and velocity `[m/s]`.
    2. We would like to add some features on top of just sending the control
       inputs.

    The low-level controller expects unit-less steering and velocity values between
    `[-127, 127]` that correspond to the minimum and maximum steering angles and
    velocities.

    This interface makes it easy to input steering angles in `[rad]` and
    velocities in `[m/s]`. Assumes very simplistic models of the low-level
    actuation. It assumes a linear steering model and a linear velocity model.
    The control interface assumes that the ESC is in the default Sports mode.
    """
    # saturation input limits to keep hardware healthy
    MAX_STEER_PERCENT = 90          # [%]
    MAX_SPEED_PERCENT = 90          # [%]
    # assumed maximum steering angle, approximately 40 degrees
    MAX_STEERING_ANGLE = 40*pi/180  # [rad]
    # By testing, the max velocity in Gear 0 is around 1.7 m/s.
    # The max velocity in Gear 2 is around 3.6 m/s.
    MAX_SPEED_0 = 1.7               # [m/s]
    MAX_SPEED_1 = 3.6               # [m/s]

    actuation = rx.namespace(
        control_top = rx.Parameter('mavros/manual_control/send'),
        odom_top = rx.Parameter('odometry/local'),
        closed_loop_speed = rx.Parameter(False),
        invert_velocity = rx.Parameter(False),
        vel_ff_gain = rx.Parameter(0.62),
        vel_kp = rx.Parameter(0.40),
        vel_ki = rx.Parameter(0.80),
        vel_int_limit = rx.Parameter(0.25),
        odom_timeout = rx.Parameter(0.5),
    )

    control_pub = rx.Publisher(ManualControl, actuation.control_top)

    def __init__(self, rate=20, use_acceleration=False, highgear=False, difflock=False):
        assert 2 <= rate <= 25, 'Actuation Interface: Publish rate outside of admissible bounds.'
        self.rate = rate
        self.acceleration = use_acceleration
        self.steering_percent = 0.0
        self.velocity_percent = 0.0
        self.highgear = highgear
        self.difflock = difflock
        self.xtr1_percent = 0.0
        self.xtr2_percent = 0.0

        # Closed-loop Feedforward + PI velocity control state
        self._closed_loop_override = None
        self._invert_velocity_override = None
        self._target_velocity = 0.0
        self._vel_err_int = 0.0
        self._meas_velocity = 0.0
        self._last_odom_time = None
        self.last_cmd_vel = 0.0

    def on_startup(self):
        self.node.get_logger().info("Starting Actuation Interface Node...")
        self.node.create_timer(1/self.rate, self.loop)
        self.node.get_logger().info("Actuation Interface is ready.")

    @rx.Subscriber(Odometry, actuation.odom_top, qos_profile=_ODOM_QOS)
    def _odom_cb(self, msg: Odometry):
        self._meas_velocity = float(msg.twist.twist.linear.x)
        self._last_odom_time = time.monotonic()

    def configure_speed_controller(
        self,
        enabled: Optional[bool] = None,
        invert_velocity: Optional[bool] = None,
    ):
        """Enable/disable closed-loop FF+PI speed control and hardware velocity inversion."""
        if enabled is not None:
            self._closed_loop_override = bool(enabled)
            if not self._closed_loop_override:
                self._vel_err_int = 0.0
        if invert_velocity is not None:
            self._invert_velocity_override = bool(invert_velocity)

    def reset_speed_integrator(self):
        """Clear the PI speed integrator (e.g. on E-stop or mode change)."""
        self._vel_err_int = 0.0

    @property
    def _use_closed_loop(self) -> bool:
        if self.acceleration:
            return False
        if self._closed_loop_override is not None:
            return self._closed_loop_override
        return bool(self.actuation.closed_loop_speed)

    @property
    def _invert_vel(self) -> bool:
        if self._invert_velocity_override is not None:
            return self._invert_velocity_override
        return bool(self.actuation.invert_velocity)

    def _compute_closed_loop_velocity(self) -> float:
        """Signed Feedforward + PI velocity controller with anti-windup and odom staleness fallback."""
        v_target = self._target_velocity
        if abs(v_target) <= 0.02:
            self._vel_err_int = 0.0
            self.last_cmd_vel = 0.0
            return 0.0

        now = time.monotonic()
        odom_fresh = (
            self._last_odom_time is not None
            and (now - self._last_odom_time) <= float(self.actuation.odom_timeout)
        )
        ff_gain = float(self.actuation.vel_ff_gain)

        if not odom_fresh:
            self._vel_err_int = 0.0
            cmd_vel = ff_gain * v_target
            self.node.get_logger().warning(
                "ActuationInterface: odometry stale, falling back to open-loop feedforward.",
                throttle_duration_sec=2.0,
            )
        else:
            dt = 1.0 / self.rate
            err = v_target - self._meas_velocity
            int_lim = float(self.actuation.vel_int_limit)
            self._vel_err_int = max(
                -int_lim, min(int_lim, self._vel_err_int + err * dt)
            )
            cmd_vel = (
                ff_gain * v_target
                + float(self.actuation.vel_kp) * err
                + float(self.actuation.vel_ki) * self._vel_err_int
            )

        # Keep commanded direction consistent with v_target (supports both forward & reverse)
        if v_target > 0.0:
            cmd_vel = max(0.0, min(self.max_speed, cmd_vel))
        else:
            cmd_vel = max(-self.max_speed, min(0.0, cmd_vel))

        self.last_cmd_vel = cmd_vel
        return cmd_vel

    def loop(self):
        """Main loop to publish ManualControl messages."""
        if self._use_closed_loop:
            cmd_vel = self._compute_closed_loop_velocity()
            vel_pct = self._speed_clip(self._speed_to_percent(cmd_vel))
            self.velocity_percent = -vel_pct if self._invert_vel else vel_pct

        msg = ManualControl()
        
        # Map steering percent to y channel [-1000, 1000]
        msg.y = - float(self.steering_percent * 10)
        
        # Map velocity percent to z channel [0, 1000], 500 is neutral
        msg.z = 1000 - float(500 + self.velocity_percent * 5)
        
        # Set enabled_extensions for SVEA (Enables aux1 and aux2 channels)
        msg.enabled_extensions = 252
        
        # Differential lock: aux1 (front) and aux2 (rear, inverted)
        if self.difflock:
            msg.aux1 = 1000.   # front diff ON
            msg.aux2 = -1000.  # rear diff ON (inverted)
        else:
            msg.aux1 = -1000.
            msg.aux2 = 1000.
        
        # High gear: aux3
        if self.highgear:
            msg.aux3 = -1000.
        else:
            msg.aux3 = 1000.

        msg.aux4 = 1000.0 - self.xtr1_percent * 20.0
        msg.aux5 = 1000 + float(self.xtr2_percent * 10)  # aux5

        self.control_pub.publish(msg)

    def send_control(self,
                     steering:Optional[float] = None,
                     vel_or_acc:Optional[float] = None):
        """Send control inputs to the low-level interface."""
        # Steering
        if steering is not None and not isnan(steering):
            steer_percent = self._steer_to_percent_and_clip(steering) 
            self.__send_steering(steer_percent)
        
        if vel_or_acc is not None and not isnan(vel_or_acc):
            if self.acceleration:
                self.__send_acceleration(vel_or_acc)
            elif self._use_closed_loop:
                self._target_velocity = float(vel_or_acc)
                if abs(self._target_velocity) <= 0.02:
                    # Immediate reset on stop / E-stop so there is no windup or lag
                    self._vel_err_int = 0.0
                    self.last_cmd_vel = 0.0
                    self.__send_velocity(0.0)
            else:
                self.last_cmd_vel = float(vel_or_acc)
                vel_percent = self._speed_to_percent(vel_or_acc)
                vel_percent = self._speed_clip(vel_percent)
                if self._invert_vel:
                    vel_percent = -vel_percent
                self.__send_velocity(vel_percent)
    
    def __send_steering(self, steering):
        self.steering_percent = steering

    def __send_velocity(self, velocity):
        self.velocity_percent = velocity

    def __send_acceleration(self, acceleration):        
        acc_percent = self._speed_to_percent(acceleration) 
        vel_percent = self._speed_clip(self.velocity_percent + acc_percent)
        self.__send_velocity(vel_percent)

    def send_xtr(self, xtr1: Optional[float] = None, xtr2: Optional[float] = None):
        if xtr1 is not None:
            self.xtr1_percent = xtr1
        if xtr2 is not None:
            self.xtr2_percent = xtr2

    def toggle_highgear(self):
        """Toggle the high gear state."""
        self.highgear = not self.highgear

    def enable_highgear(self):
        """Enable high gear."""
        self.highgear = True

    def disable_highgear(self):
        """Disable high gear."""
        self.highgear = False

    def toggle_difflock(self):
        """Toggle the differential lock state."""
        self.difflock = not self.difflock

    def enable_difflock(self): 
        """Enable the differential lock."""
        self.difflock = True

    def disable_difflock(self):
        """Disable the differential lock."""
        self.difflock = False

    def _steer_to_percent_and_clip(self, steering):
        """Convert radians to percent of max steering actuation"""
        steering = float(steering)
        steer_percent = steering*100.0/self.MAX_STEERING_ANGLE
        return min(self.MAX_STEER_PERCENT,
                               max(-self.MAX_STEER_PERCENT, steer_percent))
    
    def _speed_to_percent(self, speed):
        """Convert m/s to percent of max speed actuation"""
        speed = float(speed)
        speed_percent = speed*100.0/self.max_speed
        return speed_percent
    
    def _speed_clip(self, speed):
        """Clip speed to the maximum speed"""
        return min(self.MAX_SPEED_PERCENT,
                               max(-self.MAX_SPEED_PERCENT, speed))

    @property
    def max_speed(self) -> float:
        """Get the maximum speed, dependent on gear.

        Returns:
            The maximum speed, independent of direction
        """
        return self.MAX_SPEED_1 if self.highgear else self.MAX_SPEED_0
