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


def time_to_cover(d, v0, a, vmax):
    """Time to drive d metres starting at v0, accelerating at a up to vmax."""
    if d <= 0:
        return 0.0
    v0 = min(max(v0, 0.0), vmax)
    t_acc = (vmax - v0) / a
    d_acc = v0 * t_acc + 0.5 * a * t_acc ** 2
    if d <= d_acc:
        return (-v0 + math.sqrt(v0 ** 2 + 2 * a * d)) / a
    return t_acc + (d - d_acc) / vmax


def stop_speed(d, decel, reaction_time=0.0):
    """Fastest speed from which the car still stops within d metres.

    The car first rolls on for `reaction_time` seconds (the speed loop and
    the ESC need a moment to react), then brakes at `decel`:
        v * t_r + v^2 / (2 * decel) = d
        ->  v = decel * (-t_r + sqrt(t_r^2 + 2 d / decel))
    With t_r = 0 this is the familiar sqrt(2 * decel * d).
    """
    if d <= 0:
        return 0.0
    tr = reaction_time
    return decel * (-tr + math.sqrt(tr * tr + 2 * d / decel))


def safety_net(s_car, v, v_cmd, lights, cfg, v_boost,
               guard_distance=6.0, decel=0.8, clear_margin=0.8, reaction_time=0.0,
               hard_decel=1.5):
    """Last check on the speed command, run every control step.

    lights: (s_light, state, time_left) for each light, s_light being the next
    time the car meets it (same units as s_car).
    cfg: anything with v_max, a_max, car_front, car_rear, stop_gap
    (CarSize or eco_planner.PlannerConfig).

    Before the stop point the car may only go on if the light will be green
    when it arrives AND it can clear the light, at full gas, with
    `clear_margin` seconds of green to spare. Otherwise speed is capped so it
    can still stop in time ("stop").
    If it goes on, or is already past the stop point, it must actually get off
    the light before green ends: if the commanded speed is too slow for that,
    it is raised to `v_boost` ("clear").

    reaction_time: seconds the car keeps rolling before it really brakes. The
    eco-drive car (Tutorial 2) uses 0 because its planner already plans the
    stop; the Tutorial 3 cars rely on this rule alone, so they use ~0.3 s.
    hard_decel: braking [m/s^2] we may use to stop when the front bumper has
    already rolled past the stop point but not onto the light (the sim's ESC
    can brake ~2 m/s^2; 1.5 leaves some margin).

    Returns (new v_cmd, mode) with mode None, "stop" or "clear".
    """
    cap, boost = None, False         # lowest speed cap found / "must clear a light"
    for s_l, state, left in lights:
        if state is None or left is None:
            continue                 # never heard from this light (TrafficLights
                                     # turns that into "red" before calling us)
        # Picture the road:   car centre --> stop point --> light --> light + rear
        # stop point = where the car's CENTRE is when its front bumper is
        #              stop_gap before the light
        d_stop = s_l - cfg.car_front - cfg.stop_gap - s_car    # metres to the stop point
        d_clear = s_l + cfg.car_rear - s_car                    # metres until rear bumper is past
        if d_clear <= 0 or d_stop > guard_distance:
            continue                 # light already behind us, or still far away
        # first green window from now: green from g0 to g1 seconds from now
        # (g0 = 0 if it is green already)
        g0, g1 = green_windows(state, left)[0]
        # how long to get the whole car past the light at full gas ...
        t_clear_fast = time_to_cover(d_clear, v, cfg.a_max, cfg.v_max)
        # ... and at the pace we are going now
        t_clear_cmd = d_clear / max(v_cmd, v, 0.05)
        if d_stop >= -0.05:
            # We are before the stop point, so we can still stop: is it OK to go on?
            # It is only OK if (a) the light is green when we arrive and
            # (b) we can get past it with clear_margin seconds of green to spare.
            t_reach = max(d_stop, 0.0) / max(v, 0.05)            # time to the stop point
            go_ok = g0 <= t_reach and t_clear_fast + clear_margin <= g1
            if not go_ok:
                # Must stop: never faster than the speed from which we can
                # still stop at the stop point (see stop_speed()).
                c = stop_speed(d_stop, decel, reaction_time)
                cap = c if cap is None else min(cap, c)          # keep the strictest light
            elif d_stop < 1.0 and t_clear_cmd + clear_margin > g1:
                boost = True        # going: make sure we really clear in time
        else:
            # Past the stop point: our front bumper is inside the stop_gap
            # (or already over the light).
            d_front = s_l - cfg.car_front - s_car    # front bumper -> light [m]
            room = d_front - 0.05                    # stop 5 cm before the light itself
            if state != 'Gr' or t_clear_cmd + 0.3 > left:
                # The light isn't green, or green ends before we'd be off it.
                can_stop = (room > 0 and
                            v * reaction_time + v * v / (2 * hard_decel) <= room)
                if state != 'Gr' and can_stop:
                    # Not on the light yet, and it isn't green: stop RIGHT HERE
                    # (cap 0 = brake hard), rather than drive through.
                    # (Without this, rolling 5 cm past the stop line at red made
                    # the car "commit" and cross on red.)
                    # Why 0 and not "the speed that still stops in the room
                    # left"? That small creep speed let a waiting car inch
                    # forward (sim speed noise + speed loop) until its bumper
                    # touched the light, just as it showed yellow-green.
                    cap = 0.0
                else:
                    # Already on the light (or it is still green but ending):
                    # the only safe thing is to get off it.
                    boost = True
    if cap is not None:
        # Some light says stop: never faster than its cap.
        return min(v_cmd, cap), ("stop" if v_cmd > cap else None)
    if boost and v_cmd < v_boost:
        # Some light we are on (or about to be on) will change soon: hurry up.
        return v_boost, "clear"
    return v_cmd, None               # lights don't change anything


# --------------------------------------------------------------------------
# All the lights on the lap, as seen by one car
# --------------------------------------------------------------------------

class TrafficLights:
    """Latest state of every light on the lap + the speed rule for one car.

    Feed it the light topics (update_state / update_time_left), then call
    limit() every control step. Positions along the lap come from a LapPath,
    so the same object works for any car driving that lap.

    A light we have not heard from for `stale_after` seconds (light node not
    started, crashed, network trouble) is treated as red: the car may drive up
    to it but not through it.
    """

    # What a silent light is assumed to show: red, for a long time. With 100 s
    # left, green_windows() puts the next green ~100 s away, so safety_net
    # will never let the car through - only up to the stop point.
    UNKNOWN = ('Rd', 100.0)

    def __init__(self, path, names: Sequence[str], positions, car: CarSize,
                 guard_distance=6.0, decel=0.8, v_boost=1.0, stale_after=1.0,
                 reaction_time=0.3):
        """
        path            LapPath of the lap the car drives
        names           light names, e.g. ['light_a', 'light_b']; each light
                        publishes /<name>/state and /<name>/time_left
        positions       flat [x0, y0, x1, y1, ...] or [[x0, y0], ...] on the map
        car             CarSize (bumper offsets, gas, top speed)
        guard_distance  [m] only lights whose stop point is closer than this matter
        decel           [m/s^2] braking used to compute the "stop" speed cap
        v_boost         [m/s] speed to use when the car must clear a light
        stale_after     [s] a light silent for longer than this counts as red
        reaction_time   [s] the car rolls on this long before it really brakes
                        (speed loop + ESC lag); makes the stop speed lower
        """
        pos = np.asarray(positions, dtype=float).reshape(-1, 2)   # -> [[x, y], ...]
        if len(pos) != len(names):
            raise ValueError("need one (x, y) position per light name")
        self.path, self.car = path, car
        self.guard_distance, self.decel = guard_distance, decel
        self.v_boost, self.stale_after = v_boost, stale_after
        self.reaction_time = reaction_time
        # For every light: its position ALONG THE LAP (s, computed once by
        # projecting its map position onto the lap) plus its latest messages.
        self.lights = {n: dict(s=path.project(x, y), state=None, time_left=None, stamp=None)
                       for n, (x, y) in zip(names, pos)}

    # -- inputs (call these from the ROS subscribers) -------------------------

    def update_state(self, name, state, now):
        """A '/<name>/state' message arrived ('Rd', 'YG', 'Gr' or 'YR')."""
        self.lights[name]['state'] = state
        self.lights[name]['stamp'] = now          # remember WHEN, for the stale check

    def update_time_left(self, name, time_left, now):
        """A '/<name>/time_left' message arrived (seconds until it changes)."""
        self.lights[name]['time_left'] = float(time_left)

    # -- queries --------------------------------------------------------------

    def fresh(self, name, now):
        """True if we have both messages of this light and they are recent."""
        l = self.lights[name]
        return (l['state'] is not None and l['time_left'] is not None
                and now - l['stamp'] < self.stale_after)

    def all_fresh(self, now):
        return all(self.fresh(n, now) for n in self.lights)

    def seen(self, name, now):
        """(state, time_left) as the car should treat it right now:
        the real values if fresh, otherwise 'red for a long time'."""
        if self.fresh(name, now):
            l = self.lights[name]
            return l['state'], l['time_left']
        return self.UNKNOWN

    def next_occurrence(self, s_light, s_car):
        """Where the car meets this light next, in the same (unwrapped,
        ever-growing) units as s_car.

        The car's s keeps growing every lap (e.g. 130 m on lap 3) while the
        light's s is within the first lap (e.g. 3.6 m). Add whole laps to the
        light's s until it is ahead of the car's REAR bumper - so a light the
        car is driving over still counts until the whole car is past it.
        """
        L = self.path.length
        k = math.ceil((s_car - self.car.car_rear + 1e-3 - s_light) / L)   # laps to add
        return s_light + k * L

    def limit(self, s_car, v, v_wanted, now):
        """Speed the car may have now, given the speed it wants.
        Returns (v, mode) with mode None, "stop" or "clear" (see safety_net)."""
        # (light position ahead, state, time_left) for every light
        ahead = [(self.next_occurrence(l['s'], s_car), *self.seen(n, now))
                 for n, l in self.lights.items()]
        return safety_net(s_car, v, v_wanted, ahead, self.car, v_boost=self.v_boost,
                          guard_distance=self.guard_distance, decel=self.decel,
                          reaction_time=self.reaction_time)

    def next_light(self, s_car, now):
        """(name, metres from front bumper to the light, state, time_left) of
        the closest light ahead, or None if there are no lights.
        Only used for the human-readable status message."""
        best = None
        for n, l in self.lights.items():
            d = self.next_occurrence(l['s'], s_car) - s_car - self.car.car_front
            if best is None or d < best[1]:
                best = (n, d, *self.seen(n, now))
        return best

    def on_light(self, s_car):
        """Lights that some part of the car is on, as [(name, state), ...].

        The car covers [s_car - car_rear, s_car + car_front] along the lap.
        It is "on" a light if the light's s is inside that stretch."""
        L = self.path.length
        out = []
        for n, l in self.lights.items():
            d = (s_car - l['s']) % L               # how far the car centre is past the light
            # past by at most car_rear (rear bumper still before the light) or
            # before it by at most car_front (front bumper already past it)
            if d <= self.car.car_rear or d >= L - self.car.car_front:
                out.append((n, l['state']))
        return out

    def violations(self, s_car, strict=True):
        """Lights the car is on while it may not be. strict: anything but
        green counts; otherwise only red does. A light that never reported
        (state None, e.g. no light node running) is not counted: this is a
        monitor of what really happened, not the cautious driving rule."""
        bad = ('Rd', 'YR', 'YG') if strict else ('Rd',)
        return [(n, st) for n, st in self.on_light(s_car) if st in bad]
