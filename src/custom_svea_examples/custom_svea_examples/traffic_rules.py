"""Traffic-light rules shared by every car that has to obey the lights.

Used by the eco-drive car (Tutorial 2) and by the ACC leader and follower
(Tutorial 3). Pure Python + NumPy: no ROS and no CasADi, so it can be tested
on its own (tests/test_safety_net.py, tests/test_acc.py).

    green_windows(state, time_left)   when will this light be green?
    safety_net(...)                   speed rule for the lights ahead
    TrafficLights                     keeps the latest state of every light and
                                      applies safety_net for one car on the lap

The rule (stricter than "don't cross on red"): the car may only be on a light
while it is green. Both yellows count as "do not enter". Before its stop point
the car only goes on if the light will be green when it gets there AND it can
get its whole body past the light before green ends. Otherwise its speed is
capped so it stops in time.
"""

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

# Light cycle, must match scripts/traffic_light.py
RED_TIME = 5.0
YELLOW_TIME = 2.0
GREEN_TIME = 5.0
CYCLE_TIME = RED_TIME + YELLOW_TIME + GREEN_TIME + YELLOW_TIME   # 14 s


# --------------------------------------------------------------------------
# When is a light green?
# --------------------------------------------------------------------------

def green_windows(state: str, time_left: float, until: float = 120.0,
                  red_time: float = RED_TIME, yellow_time: float = YELLOW_TIME,
                  green_time: float = GREEN_TIME) -> List[Tuple[float, float]]:
    """All green periods (start, end), in seconds from now, up to ``until``.

    state      what the light shows now: 'Rd', 'YG', 'Gr' or 'YR'
    time_left  seconds until it changes
    Only real green ('Gr') counts; both yellows are treated as "do not cross".
    """
    cycle = red_time + 2 * yellow_time + green_time
    # start of the current-or-next green, measured from now
    start = {
        'Gr': time_left - green_time,                      # began in the past
        'YG': time_left,
        'Rd': time_left + yellow_time,
        'YR': time_left + red_time + yellow_time,
    }.get(state)
    if start is None:
        raise ValueError(f"unknown light state {state!r}")
    wins = []
    while start < until:
        wins.append((max(0.0, start), start + green_time))
        start += cycle
    return wins


# --------------------------------------------------------------------------
# Speed rule for the lights ahead (the Tutorial 2 "safety net")
# --------------------------------------------------------------------------

@dataclass
class CarSize:
    """What the light rule needs to know about the car.

    Same field names as eco_planner.PlannerConfig, so either can be passed.
    Bumper offsets from svea.urdf.xacro: front axle 0.19 m and lidar ~0.36 m
    ahead of base_link, rear axle 0.15 m behind.
    """
    v_max: float = 1.0          # [m/s]
    a_max: float = 0.4          # [m/s^2] gas the rule assumes when clearing a light
    car_front: float = 0.45     # [m] centre point -> front bumper
    car_rear: float = 0.25      # [m] centre point -> rear bumper
    stop_gap: float = 0.20      # [m] stop at least this far before the light

    @property
    def length(self):
        return self.car_front + self.car_rear
