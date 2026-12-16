"""Speed logic of the traffic-light-aware leader (Tutorial 3, Task 2).

Pure Python, no ROS: scripts/traffic_pure_pursuit.py (the ROS node) and
scripts/acc_sim.py (the two-car simulation) both use this class.

The stock pure_pursuit.py drives at one constant target speed and has no
idea traffic lights exist: it drives straight through a red light. The
leader of Task 2 does the same, EXCEPT that a traffic-light rule can lower
its speed (to stop before a light that isn't green) or raise it (to get off a
light that is about to change). That rule is traffic_rules.TrafficLights -
exactly the same rule the follower uses in Task 3.

Each control step:
    1. where am I along the lap?        (LapPath.track)
    2. what speed do I want?            (target_velocity, like pure_pursuit)
    3. what do the lights allow?        (TrafficLights.limit)
    4. change the speed smoothly        (SpeedRamp; hard braking only for a light)
The ROS node then turns the result into a command with SpeedPI.
"""

import math
from typing import Optional

from custom_svea_examples.acc import SpeedRamp
from custom_svea_examples.traffic_rules import TrafficLights


class LeaderSpeed:

    def __init__(self, path, target_velocity: float,
                 lights: Optional[TrafficLights] = None,
                 max_velocity=1.0, max_accel=0.4, max_decel=0.8, emergency_decel=2.0):
        """
        path             LapPath of the lap (to know where the lights are)
        target_velocity  [m/s] cruise speed, like pure_pursuit.py's parameter
        lights           TrafficLights, or None to ignore lights (stock behaviour)
        max_velocity     [m/s] never faster, not even to clear a light
        max_accel        [m/s^2] comfortable speed-up
        max_decel        [m/s^2] comfortable braking
        emergency_decel  [m/s^2] harder braking, only when a light demands it
        """
        self.path = path
        self.target_velocity = target_velocity
        self.lights = lights
        self.max_velocity = max_velocity
        self.ramp = SpeedRamp(max_accel, max_decel, emergency_decel)
        self.s = None                 # my position along the lap [m], keeps growing

    def step(self, x, y, v, now, dt):
        """One control step. x, y [m] and v [m/s] are my measured state,
        now [s] any forward-running clock, dt [s] time since the last step.
        Returns a dict with 'v_ref' (the speed to drive) and plot values."""
        self.s = self.path.track(x, y, self.s)          # where am I on the lap?

        # 2. what we would like: the constant cruise speed of pure_pursuit.py
        target = min(self.target_velocity, self.max_velocity)
        hard_cap = math.inf          # only a light may force hard braking
        mode, light_mode = "drive", None

        # 3. the lights may overrule that
        if self.lights is not None:
            v_light, light_mode = self.lights.limit(self.s, v, target, now)
            if light_mode == "stop":
                target = v_light                         # slow down / stop at the line
                hard_cap = v_light                       # brake hard if we must
                mode = "stop for light"
            elif light_mode == "clear":
                target = min(v_light, self.max_velocity) # get off the light in time
                mode = "clear the light"

        # 4. smooth changes (see acc.SpeedRamp)
        v_ref, emergency = self.ramp.step(target, dt, hard_cap)
        if emergency:
            mode += " (hard braking)"
        return dict(v_ref=v_ref, target=target, s=self.s, mode=mode,
                    light_mode=light_mode, emergency=emergency)
