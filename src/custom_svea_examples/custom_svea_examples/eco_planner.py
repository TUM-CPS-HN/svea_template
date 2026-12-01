"""Eco-drive speed planner (Tutorial 2: Task 1 + bonus).

Pure Python + CasADi, no ROS, so it can be tested and plotted on its own.

IN ONE SENTENCE
---------------
Given where the car is, how fast it goes and when each light will be green,
find the speed at every moment that is smooth (saves energy), respects the
car's limits, and passes every light only while it is green.

THE MATH
--------
Everything is measured along the route: s = metres driven along the path.
(On a straight leg that is just distance; on the lap it follows the curves,
see lap_path.py.)

Decision variables over N steps of dt seconds:
    s_k  position   v_k  speed   a_k  acceleration (gas > 0, brake < 0)

Rules (constraints):
    s[k+1] = s[k] + dt*v[k]               moving updates position
    v[k+1] = v[k] + dt*a[k]               accelerating updates speed
    0 <= v[k] <= v_limit(s[k])            1 m/s on straights, less in corners
    a_min <= a[k] <= a_max                gentle gas / brake
    s[0] = s0,  v[0] = v0                 start from where the car is
    s[k] <= goal,  s[N] = goal            finish at the goal and stop

  For every light i, with a chosen green window [g0, g1]:
    s(g0) + front + gap <= light_s        nose still before the light when green starts
    s(g1) - rear       >= light_s         whole car past the light when green ends
  The car only moves forward, so these two together mean it crosses during
  green. (front/rear = how far the bumpers stick out from the car's centre
  point, gap = safety distance; the car is not a dot.)

Score to minimise (cost):
    w_energy * sum(a^2) dt               big gas/brake = wasted energy
  + w_jerk   * sum((a[k+1]-a[k])^2)/dt   sudden changes = jerky
  + w_time   * sum(goal - s[k]) dt       metres still to go, every second
                                           -> pushes the car to arrive sooner

Why sum(a^2) and not real joules? Real energy is about mass * a * v. Mass is
just a constant multiplier, so it doesn't change WHICH plan is best. We still
report joules if you give the mass (PlannerConfig.mass_kg).

Which green window? Each light has several upcoming green windows. We try the
sensible combinations (one window per light), solve each, and keep the
cheapest plan that works.
"""

import itertools
import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import casadi as ca
import numpy as np

# Light cycle, must match scripts/traffic_light.py
RED_TIME = 5.0
YELLOW_TIME = 2.0
GREEN_TIME = 5.0
CYCLE_TIME = RED_TIME + YELLOW_TIME + GREEN_TIME + YELLOW_TIME   # 14 s


# --------------------------------------------------------------------------
# 1. When is each light green?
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


@dataclass
class Light:
    """A traffic light: where it is on the route (s) and when it is green."""
    s: float
    windows: List[Tuple[float, float]]
    name: str = "light"


# --------------------------------------------------------------------------
# 2. Settings
# --------------------------------------------------------------------------

@dataclass
class PlannerConfig:
    # car limits (small SVEA car)
    v_max: float = 1.0          # [m/s]   top speed
    a_max: float = 0.4          # [m/s^2] gentlest useful gas  (as acc_follower.py)
    a_min: float = -0.8         # [m/s^2] max brake            (as acc_follower.py)
    mass_kg: Optional[float] = None   # only used to report energy in joules

    # car size, from svea.urdf.xacro: front axle 0.19 m and lidar ~0.36 m ahead
    # of base_link, rear axle 0.15 m behind -> bumpers roughly:
    car_front: float = 0.45     # [m] centre point -> front bumper
    car_rear: float = 0.25      # [m] centre point -> rear bumper
    stop_gap: float = 0.20      # [m] stop at least this far before the light

    # timing safety: don't plan right at the edge of green
    margin_start: float = 0.5   # [s]
    margin_end: float = 1.0     # [s]

    # score weights
    w_energy: float = 1.0
    w_jerk: float = 0.05
    w_time: float = 0.02

    # discretisation
    dt: float = 0.25            # [s]
    horizon: float = 40.0       # [s]

    # how many extra green cycles we are willing to wait at each light
    max_wait_cycles: int = 1

    # True: stop exactly at the goal. False: just keep driving (used when
    # re-planning while moving and the goal is still far away)
    stop_at_goal: bool = True


@dataclass
class Plan:
    t: np.ndarray               # time [s], N+1 values
    s: np.ndarray               # position along route [m]
    v: np.ndarray               # speed [m/s]
    a: np.ndarray               # acceleration [m/s^2], N values
    energy: float               # sum(a^2)*dt  (the score's energy part)
    energy_J: Optional[float]   # mass * sum(max(0, a*v))*dt, if mass known
    cost: float
    windows: Tuple[Tuple[float, float], ...]   # chosen green window per light
    cross_times: Tuple[float, ...]             # when the car's centre passes each light
    arrival_time: float

    @property
    def a_full(self):
        return np.append(self.a, self.a[-1])

    def speed_at(self, t):
        """Planned speed at elapsed time t (for the tracking controller)."""
        return float(np.interp(t, self.t, self.v))


# --------------------------------------------------------------------------
# 3. Solve ONE problem (one green window chosen per light)
# --------------------------------------------------------------------------

def _solve(s0, v0, goal_s, lights, chosen, cfg, speed_limit) -> Optional[Plan]:
    dt = cfg.dt
    N = int(round(cfg.horizon / dt))

    opti = ca.Opti()
    s = opti.variable(N + 1)
    v = opti.variable(N + 1)
    a = opti.variable(N)

    # start from the current state
    opti.subject_to(s[0] == s0)
    opti.subject_to(v[0] == v0)

    # motion: position and speed update every step
    for k in range(N):
        opti.subject_to(s[k + 1] == s[k] + dt * v[k])
        opti.subject_to(v[k + 1] == v[k] + dt * a[k])

    # car limits
    opti.subject_to(opti.bounded(cfg.a_min, a, cfg.a_max))
    opti.subject_to(v >= 0)
    if speed_limit is None:
        opti.subject_to(v <= cfg.v_max)
    else:
        # speed limit depends on WHERE the car is (slower in corners)
        far = max(goal_s, s0 + cfg.v_max * cfg.horizon)
        grid = np.arange(s0 - 1.0, far + 1.0, 0.05)
        vlim = ca.interpolant("vlim", "bspline", [grid],
                              np.minimum(cfg.v_max, speed_limit(grid)))
        for k in range(N + 1):
            opti.subject_to(v[k] <= vlim(s[k]))

    # end at the goal (or, when re-planning on the move, just keep driving)
    if cfg.stop_at_goal:
        opti.subject_to(s <= goal_s)
        opti.subject_to(s[N] == goal_s)

    # traffic lights
    for light, (g0, g1) in zip(lights, chosen):
        already_green = g0 <= 0.0
        g0, g1 = g0 + cfg.margin_start, g1 - cfg.margin_end
        if g1 <= g0:
            return None
        # step index at/after g0 and at/before g1 (always the safe side)
        k0, k1 = math.ceil(g0 / dt), math.floor(g1 / dt)
        if k0 > N:
            return None                    # green starts after the horizon
        k1 = min(k1, N)                    # crossing earlier is still safe
        if not already_green and k0 <= N:
            # stop point before the light; if the car already rolled a bit past
            # it, just don't move further until green
            stop_point = max(light.s - cfg.car_front - cfg.stop_gap, s0)
            opti.subject_to(s[k0] <= stop_point)
        opti.subject_to(s[k1] - cfg.car_rear >= light.s)

    # score
    energy = ca.sumsqr(a) * dt
    jerk = ca.sumsqr(a[1:] - a[:-1]) / dt
    remaining = dt * ca.sum1(goal_s - s)
    opti.minimize(cfg.w_energy * energy + cfg.w_jerk * jerk + cfg.w_time * remaining)

    # starting guess for the solver: drive steadily to the goal
    end_guess = goal_s if cfg.stop_at_goal else s0 + 0.5 * cfg.v_max * cfg.horizon
    opti.set_initial(s, np.linspace(s0, end_guess, N + 1))
    opti.set_initial(v, (end_guess - s0) / cfg.horizon)

    opti.solver("ipopt", {"ipopt.print_level": 0, "print_time": 0,
                          "ipopt.sb": "yes", "ipopt.max_iter": 500})
    try:
        sol = opti.solve()
    except RuntimeError:
        return None          # no plan exists for this choice of windows

    s_v, v_v, a_v = sol.value(s), sol.value(v), sol.value(a)
    t = dt * np.arange(N + 1)
    cross = tuple(float(np.interp(l.s, s_v, t)) for l in lights)
    reached = np.nonzero(s_v >= goal_s - 1e-3)[0]
    energy_J = (cfg.mass_kg * float(np.sum(np.maximum(0.0, a_v * v_v[:-1])) * dt)
                if cfg.mass_kg else None)
    return Plan(t=t, s=s_v, v=v_v, a=a_v,
                energy=float(np.sum(a_v ** 2) * dt), energy_J=energy_J,
                cost=float(sol.value(opti.f)), windows=tuple(chosen),
                cross_times=cross,
                arrival_time=float(t[reached[0]]) if len(reached) else float(t[-1]))


# --------------------------------------------------------------------------
# 4. Try the sensible window choices and keep the best
# --------------------------------------------------------------------------

def _earliest_arrival(s0, v0, targets, cfg, speed_limit):
    """Fastest possible time to reach each target s (full gas, obey limits)."""
    s, v, t, out = s0, v0, 0.0, []
    for target in sorted(targets):
        while s < target and t < 10 * cfg.horizon:
            vmax = cfg.v_max if speed_limit is None else min(cfg.v_max, float(speed_limit(s)))
            v = min(v + cfg.a_max * cfg.dt, vmax)
            s += max(v, 1e-3) * cfg.dt
            t += cfg.dt
        out.append(t)
    return out


def plan(s0: float, v0: float, goal_s: float, lights: Sequence[Light],
         cfg: Optional[PlannerConfig] = None,
         speed_limit: Optional[Callable] = None) -> Optional[Plan]:
    """Best plan, or None if the car cannot make any green window.

    s0, v0       car's current position along the route and speed
    goal_s       where to stop
    lights       traffic lights (any number), positions along the route
    speed_limit  optional function s -> max speed (for curves, see LapPath)
    """
    cfg = cfg or PlannerConfig()

    # measured speed can be a bit noisy: never start above the allowed speed
    v_cap = cfg.v_max if speed_limit is None else min(cfg.v_max, float(speed_limit(s0)))
    v0 = float(np.clip(v0, 0.0, v_cap))

    # only lights whose front bumper hasn't reached them, and before the goal
    ahead = sorted((l for l in lights if s0 + cfg.car_front < l.s < goal_s),
                   key=lambda l: l.s)

    # for each light keep only windows that are reachable and not absurdly late
    earliest = _earliest_arrival(s0, v0, [l.s + cfg.car_rear for l in ahead],
                                 cfg, speed_limit)
    options = []
    for light, t_min in zip(ahead, earliest):
        ok = [w for w in light.windows
              if w[1] - cfg.margin_end >= t_min and w[0] + cfg.margin_start < cfg.horizon]
        options.append(ok[:1 + cfg.max_wait_cycles])
    if any(len(o) == 0 for o in options):
        return None

    best = None
    for chosen in itertools.product(*options):
        # a later light can't be crossed before an earlier one
        if any(w2[1] < w1[0] for w1, w2 in zip(chosen, chosen[1:])):
            continue
        p = _solve(s0, v0, goal_s, ahead, chosen, cfg, speed_limit)
        if p is not None and (best is None or p.cost < best.cost):
            best = p
    return best


# --------------------------------------------------------------------------
# 5. Run the planner in its own process (used by the ROS node)
# --------------------------------------------------------------------------

def planner_worker(conn, cfg: PlannerConfig, waypoints, corner_radius, a_lat_max):
    """Loop in a separate process: receive a job, send back a Plan (or None).

    Solving can take ~0.1-1 s; doing it in another process means the car's
    control loop never has to wait for it.
    """
    from custom_svea_examples.lap_path import LapPath
    path = LapPath(waypoints, corner_radius=corner_radius, v_max=cfg.v_max,
                   a_lat_max=a_lat_max)
    while True:
        job = conn.recv()
        if job is None:
            return
        job_id, s0, v0, goal, lights = job
        try:
            p = plan(s0, v0, goal, [Light(*l) for l in lights], cfg,
                     speed_limit=path.speed_limit)
        except Exception:          # never let the worker die
            p = None
        conn.send((job_id, p))


# --------------------------------------------------------------------------
# 6. Safety net (independent of the planner)
# --------------------------------------------------------------------------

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


def safety_net(s_car, v, v_cmd, lights, cfg: PlannerConfig, v_boost,
               guard_distance=6.0, decel=0.8, clear_margin=0.8):
    """Last check on the speed command, run every control step.

    lights: (s_light, state, time_left) for each light, s_light being the next
    time the car meets it (same units as s_car).

    Before the stop point the car may only go on if the light will be green
    when it arrives AND it can clear the light, at full gas, with
    `clear_margin` seconds of green to spare. Otherwise speed is capped so it
    can still stop in time ("stop").
    If it goes on, or is already past the stop point, it must actually get off
    the light before green ends: if the commanded speed is too slow for that,
    it is raised to `v_boost` ("clear").

    Returns (new v_cmd, mode) with mode None, "stop" or "clear".
    """
    cap, boost = None, False
    for s_l, state, left in lights:
        if state is None or left is None:
            continue
        d_stop = s_l - cfg.car_front - cfg.stop_gap - s_car    # to the stop point
        d_clear = s_l + cfg.car_rear - s_car                    # until rear bumper is past
        if d_clear <= 0 or d_stop > guard_distance:
            continue
        g0, g1 = green_windows(state, left)[0]
        t_clear_fast = time_to_cover(d_clear, v, cfg.a_max, cfg.v_max)
        t_clear_cmd = d_clear / max(v_cmd, v, 0.05)             # at the current pace
        if d_stop >= -0.05:
            # can still stop here: is it OK to go on?
            t_reach = max(d_stop, 0.0) / max(v, 0.05)
            go_ok = g0 <= t_reach and t_clear_fast + clear_margin <= g1
            if not go_ok:
                c = math.sqrt(2 * decel * max(d_stop, 0.0))
                cap = c if cap is None else min(cap, c)
            elif d_stop < 1.0 and t_clear_cmd + clear_margin > g1:
                boost = True        # going: make sure we really clear in time
        else:
            # committed (front past the stop point): get off the light
            if state != 'Gr' or t_clear_cmd + 0.3 > left:
                boost = True
    if cap is not None:
        return min(v_cmd, cap), ("stop" if v_cmd > cap else None)
    if boost and v_cmd < v_boost:
        return v_boost, "clear"
    return v_cmd, None
