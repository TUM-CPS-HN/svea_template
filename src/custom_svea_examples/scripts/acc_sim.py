#! /usr/bin/env python3
"""Two-car ACC simulation WITHOUT ROS (Tutorial 3, "Testing the Solution").

    python3 acc_sim.py                 # one run of each task + a sweep, prints a table
    python3 acc_sim.py --plot out.png  # also plot one Task 3 run

Why another simulation? One run in the ROS simulator takes as long as it
drives (7 minutes for a few laps). The tutorial asks to try "different
gain/threshold values and different light positions/timings to make sure
your solution isn't overfit to the defaults". This file runs the SAME code
as the ROS nodes (acc.AccFollower, leader_speed.LeaderSpeed,
traffic_rules.TrafficLights, acc.SpeedPI) on a copy of the simulator's car
model, about 50x faster than real time, so we can sweep many settings.

What is copied from the ROS side, so results carry over
--------------------------------------------------------
* The car (custom_svea_core/scripts/sim_svea.py + models/bicycle.py):
  bicycle model at 40 Hz, the car reaches command / 1.27 (PERC_TO_LLI_COEFF),
  speed noise 0.05 m/s and steering noise 0.1 rad per step, ESC lag 0.1 s,
  acceleration limited to 2 m/s^2. Also its quirk: it compares only the
  whole SECONDS of the last command's time stamp, so right after each full
  second a fresh command can count as "too old" and the car gets 0 speed for
  a step (the small speed dips you see in Foxglove).
* The leader: the steering of pure_pursuit.py (leg by leg, switch 0.55 m
  before the corner). Task 1 uses its stock speed controller
  (PurePursuitController.compute_velocity); tasks 2/3 use LeaderSpeed.
* The follower: AccFollower + SpeedPI + pure pursuit along the lap, 20 Hz.
* The lights: traffic_light.py's cycle (red 5 s, yellow 2, green 5,
  yellow 2), checked 10 times a second, started one after the other like
  acc.launch.py does.
"""

import argparse
import math
import os
import sys
from dataclasses import dataclass, field, replace

import numpy as np

# make custom_svea_examples importable without building the ROS package
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from custom_svea_examples.acc import AccFollower, AccParams, SpeedPI  # noqa: E402
from custom_svea_examples.lap_path import LapPath  # noqa: E402
from custom_svea_examples.leader_speed import LeaderSpeed  # noqa: E402
from custom_svea_examples.traffic_rules import (  # noqa: E402
    CarSize, TrafficLights, GREEN_TIME, RED_TIME, YELLOW_TIME)

# ---- same layout as launch/acc.launch.py -----------------------------------
POINTS = [-0.38, 0.96, 15.0, -2.69, 18.13, 10.64, 3.22, 14.32]
LIGHTS = [("light_a", 3.34, 0.90), ("light_b", 16.6, 4.0),
          ("light_c", 10.7, 12.5), ("light_d", 1.4, 7.6)]
LIGHT_STAGGER = [0.0, 4.0, 3.0, 5.0]      # seconds between starting the lights

# ---- simulator constants (sim_svea.py, bicycle.py, pure_pursuit.py) --------
SIM_DT = 0.025               # [s] sim_svea time_step (40 Hz)
TAU = 0.1                    # [s] ESC lag (Bicycle4DWithESC.TAU)
ACCEL_MAX = 2.0              # [m/s^2] Bicycle4D.ACCEL_MAX
WHEELBASE_SIM = 0.32         # [m] Bicycle4D.L
WHEELBASE_PP = 0.324         # [m] PurePursuitController.L
LLI = 1.27                   # sim_svea.PERC_TO_LLI_COEFF: car reaches command / 1.27
MAX_STEER = math.radians(40) * 0.9   # actuation clips at 90 % of 40 deg
MAX_CMD = 1.7 * 0.9          # [m/s] actuation clips at 90 % of 1.7 m/s
SPEED_NOISE, STEER_NOISE = 0.05, 0.1
LFC, K_LOOK = 0.6, 0.1       # PurePursuitController look-ahead: Lfc + k * v


# ============================================================================
# The simulated car
# ============================================================================

class SimCar:
    """sim_svea.py in a few lines: bicycle model + ESC lag + noise."""

    def __init__(self, x, y, yaw, rng):
        self.x, self.y, self.yaw, self.v = x, y, yaw, 0.0
        self.rng = rng
        self.steer_cmd = self.vel_cmd = 0.0
        self.last_cmd_t = -10.0

    def command(self, steering, velocity, t):
        """Like ActuationInterface.send_control: clip, then store."""
        self.steer_cmd = float(np.clip(steering, -MAX_STEER, MAX_STEER))
        self.vel_cmd = float(np.clip(velocity, -MAX_CMD, MAX_CMD))
        self.last_cmd_t = t

    def step(self, t):
        delta = self.steer_cmd / LLI + self.rng.normal(0, STEER_NOISE)
        v_in = self.vel_cmd / LLI + self.rng.normal(0, SPEED_NOISE)
        # sim_svea's freshness check compares whole seconds only
        if not (math.floor(t) - math.floor(self.last_cmd_t)) < 0.2:
            delta, v_in = 0.0, 0.0
        delta = float(np.clip(delta, -math.radians(40), math.radians(40)))
        accel = float(np.clip((v_in - self.v) / TAU, -ACCEL_MAX, ACCEL_MAX))
        self.x += self.v * math.cos(self.yaw) * SIM_DT
        self.y += self.v * math.sin(self.yaw) * SIM_DT
        self.yaw += self.v / WHEELBASE_SIM * math.tan(delta) * SIM_DT
        self.v += accel * SIM_DT

    @property
    def state(self):
        return self.x, self.y, self.yaw, self.v


def pursuit_steering(state, target):
    """PurePursuitController.compute_steering."""
    x, y, yaw, v = state
    alpha = math.atan2(target[1] - y, target[0] - x) - yaw
    lf = K_LOOK * v + LFC
    return math.atan2(2.0 * WHEELBASE_PP * math.sin(alpha) / lf, 1.0)


class LegSteering:
    """The steering of pure_pursuit.py / traffic_pure_pursuit.py: drive leg
    by leg toward the waypoints, switch 0.55 m before the end of a leg."""

    SWITCH = 0.55

    def __init__(self, points, x, y):
        self.pts = np.array(points).reshape(-1, 2)
        self.curr = 0
        self._set_leg(np.array([x, y]))

    def _set_leg(self, start):
        self.start = start
        d = self.pts[self.curr] - start
        self.length = float(np.linalg.norm(d))
        self.dir = d / self.length if self.length else d

    def target(self, x, y, v):
        pos = np.array([x, y])
        prog = max(0.0, float((pos - self.start) @ self.dir))
        if self.length - prog <= min(self.SWITCH, self.length / 2):
            prev = self.pts[self.curr].copy()
            self.curr = (self.curr + 1) % len(self.pts)
            self._set_leg(prev)
            prog = max(0.0, float((pos - self.start) @ self.dir))
        along = min(prog + LFC + K_LOOK * v, self.length)
        return self.start + along * self.dir


class StockSpeed:
    """PurePursuitController.compute_velocity (Task 1's leader): a weak PI,
    so the stock leader only reaches ~80 % of target_velocity."""

    def __init__(self, target):
        self.target, self.error_sum = target, 0.0

    def step(self, v):
        err = self.target - v
        proposed = self.target + 0.15 * err + 0.01 * self.error_sum
        sat = max(-1.0, min(1.0, proposed))
        if proposed == sat:
            self.error_sum = max(-10.0, min(10.0, self.error_sum + err * 0.01))
        return sat


class SimLight:
    """traffic_light.py: starts red, checks its clock 10 times a second."""

    NEXT = {'Rd': 'YG', 'YG': 'Gr', 'Gr': 'YR', 'YR': 'Rd'}
    DUR = {'Rd': RED_TIME, 'YG': YELLOW_TIME, 'Gr': GREEN_TIME, 'YR': YELLOW_TIME}

    def __init__(self, name, start_t):
        self.name, self.start_t = name, start_t
        self.state, self.t0, self.time_left = None, None, None

    def tick(self, t):
        if t < self.start_t:
            return
        if self.state is None:
            self.state, self.t0 = 'Rd', t
        self.time_left = self.t0 + self.DUR[self.state] - t
        if self.time_left <= 0:
            self.state, self.t0 = self.NEXT[self.state], t
            self.time_left = self.DUR[self.state]


# ============================================================================
# One run
# ============================================================================

@dataclass
class Scenario:
    task: int = 3
    T: float = 400.0                   # [s] simulated time
    leader_velocity: float = 0.5
    leader_start: float = 1.2          # same as acc.launch.py
    spacing: float = 2.5
    light_delay: float = 0.0
    follower_delay: float = 4.0        # the follower node starts ~4 s later (seen in ROS)
    params: AccParams = field(default_factory=AccParams)
    leader_silent_at: float = math.inf # leader odometry stops arriving at this time
    seed: int = 0


def start_pose(back):
    """Same as acc.launch.pose_before_first_point."""
    xs, ys = POINTS[0::2], POINTS[1::2]
    ax, ay, bx, by = xs[-1], ys[-1], xs[0], ys[0]
    n = math.hypot(bx - ax, by - ay)
    dx, dy = (bx - ax) / n, (by - ay) / n
    return bx - back * dx, by - back * dy, math.atan2(dy, dx)


def run(sc: Scenario, keep_log=False):
    rng = np.random.default_rng(sc.seed)
    path = LapPath(np.array(POINTS).reshape(-1, 2).tolist(), corner_radius=0.8,
                   v_max=sc.params.max_velocity, a_lat_max=0.5)
    car = CarSize(v_max=sc.params.max_velocity, a_max=sc.params.max_accel)
    names = [n for n, _, _ in LIGHTS]
    positions = [c for _, x, y in LIGHTS for c in (x, y)]

    def lights_for_a_car():
        # each node has its own TrafficLights (its own subscriptions)
        return TrafficLights(path, names, positions, car, decel=sc.params.max_decel,
                             v_boost=sc.params.max_velocity, reaction_time=sc.params.reaction_time)

    use_lights = sc.task >= 2
    starts = np.cumsum(LIGHT_STAGGER) + sc.light_delay
    sim_lights = [SimLight(n, s) for n, s in zip(names, starts)] if use_lights else []

    lead = SimCar(*start_pose(sc.leader_start), rng)
    foll = SimCar(*start_pose(sc.leader_start + sc.spacing), rng)

    # the leader's brain
    steer = LegSteering(POINTS, lead.x, lead.y)
    lead_lights = lights_for_a_car()
    if sc.task == 1:
        stock = StockSpeed(sc.leader_velocity)
    else:
        lspeed = LeaderSpeed(path, sc.leader_velocity, lead_lights,
                             max_velocity=sc.params.max_velocity, max_accel=sc.params.max_accel,
                             max_decel=sc.params.max_decel, emergency_decel=sc.params.emergency_decel)
        lpi = SpeedPI()
    # the follower's brain
    foll_lights = lights_for_a_car()
    acc = AccFollower(path, sc.params, car, foll_lights if sc.task == 3 else None)
    fpi = SpeedPI()

    # a "true" tracker of both cars (for measuring, not used for control)
    s_true = {'a': None, 'b': None}
    res = dict(min_gap=math.inf, entries={'leader': 0, 'follower': 0},
               red_entries={'leader': 0, 'follower': 0}, alone_stops=0, gap_err=[])
    was_on = {'leader': False, 'follower': False}
    alone_before, last_alone = False, -math.inf
    log = {k: [] for k in ["t", "gap", "dgap", "va", "vb", "f_on", "l_on", "mode"]}

    lead_dt = 0.1 if sc.task == 1 else 0.05
    next_lead, next_foll, next_light = 0.0, sc.follower_delay, 0.0
    t = 0.0
    while t < sc.T:
        # lights tick at 10 Hz; both cars receive their messages
        if t >= next_light - 1e-9:
            next_light += 0.1
            for L in sim_lights:
                L.tick(t)
                if L.state is not None:
                    for tl in (lead_lights, foll_lights):
                        tl.update_state(L.name, L.state, t)
                        tl.update_time_left(L.name, L.time_left, t)

        # follower hears the leader's odometry (40 Hz) unless it went silent
        if t < sc.leader_silent_at:
            acc.on_leader(lead.x, lead.y, lead.v, t)

        # leader control
        if t >= next_lead - 1e-9:
            next_lead += lead_dt
            tgt = steer.target(lead.x, lead.y, lead.v)
            st = pursuit_steering(lead.state, tgt)
            if sc.task == 1:
                lead.command(st, stock.step(lead.v), t)
            else:
                out = lspeed.step(lead.x, lead.y, lead.v, t, lead_dt)
                lead.command(st, lpi.step(out['v_ref'], lead.v, lead_dt), t)

        # follower control
        if t >= next_foll - 1e-9:
            next_foll += 0.05
            fo = acc.step(foll.x, foll.y, foll.v, t, 0.05)
            target = acc.steer_target(foll.v, LFC, K_LOOK)
            foll.command(pursuit_steering(foll.state, target), fpi.step(fo['v_ref'], foll.v, 0.05), t)
            # gap error only while really following closely (not while
            # catching up after a light split the cars)
            if (fo['mode'] in ("follow", "collision limit") and t > 60
                    and fo['gap'] < fo['desired_gap'] + 1.0):
                res['gap_err'].append(fo['gap'] - fo['desired_gap'])

        lead.step(t)
        foll.step(t)
        t += SIM_DT

        # ---- measuring (from the true positions) ---------------------------
        s_true['a'] = path.track(lead.x, lead.y, s_true['a'])
        s_true['b'] = path.track(foll.x, foll.y, s_true['b'])
        gap = (s_true['a'] - s_true['b']) % path.length - car.length
        res['min_gap'] = min(res['min_gap'], gap)
        for who, s in (('leader', s_true['a']), ('follower', s_true['b'])):
            # judge against the REAL light states (a fresh TrafficLights view)
            bad = [(L.name, L.state) for L in sim_lights
                   if L.state in ('Rd', 'YR', 'YG') and _on(path, car, s, L.name, foll_lights)]
            on = bool(bad)
            if on and not was_on[who]:
                res['entries'][who] += 1
                res['red_entries'][who] += any(st == 'Rd' for _, st in bad)
            was_on[who] = on
        if use_lights and t >= sc.follower_delay:
            alone = ("stop for light" in fo['mode'] and foll.v < 0.05 and lead.v > 0.2)
            # count each stop once: speed noise can flip `alone` on and off
            if alone and not alone_before and t - last_alone > 5.0:
                res['alone_stops'] += 1
            if alone:
                last_alone = t
            alone_before = alone
        if keep_log and int(round(t / SIM_DT)) % 4 == 0:
            for k, val in [("t", t), ("gap", gap), ("dgap", fo['desired_gap'] if t > sc.follower_delay else np.nan),
                           ("va", lead.v), ("vb", foll.v), ("f_on", was_on['follower']),
                           ("l_on", was_on['leader']), ("mode", fo['mode'] if t > sc.follower_delay else "")]:
                log[k].append(val)

    res['laps'] = (s_true['b'] - path.project(*start_pose(sc.leader_start + sc.spacing)[:2])) / path.length
    e = np.array(res.pop('gap_err')) if res['gap_err'] else np.array([np.nan])
    res['mean_abs_gap_err'] = float(np.mean(np.abs(e)))
    if keep_log:
        res['log'] = {k: np.array(v) for k, v in log.items()}
    return res


def _on(path, car, s, name, tl):
    """Is a car whose centre is at s (along the lap) on light `name`?"""
    d = (s - tl.lights[name]['s']) % path.length
    return d <= car.car_rear or d >= path.length - car.car_front


# ============================================================================
# Main: one run per task, then a sweep
# ============================================================================

def describe(sc, r):
    # nan = the follower was never close behind the leader (e.g. a light split
    # them and its cruise speed was too close to the leader's to catch up)
    err = ("never close  " if math.isnan(r['mean_abs_gap_err'])
           else f"{r['mean_abs_gap_err']:.3f} m")
    return (f"task {sc.task} | laps {r['laps']:4.1f} | min gap {r['min_gap']:5.2f} m | "
            f"mean |gap err| {err} | non-green entries "
            f"L {r['entries']['leader']} F {r['entries']['follower']} "
            f"(red L {r['red_entries']['leader']} F {r['red_entries']['follower']}) | "
            f"follower stopped alone {r['alone_stops']}")


def sweep():
    """Task 3 with many light timings, gains and speeds. Returns rows."""
    base = AccParams()
    variants = [("defaults", {}, {}),
                ("short gap h=0.6 s", dict(time_headway=0.6), {}),
                ("long gap h=1.5 s", dict(time_headway=1.5), {}),
                ("soft k_gap=0.3", dict(k_gap=0.3), {}),
                ("stiff k_gap=1.0", dict(k_gap=1.0), {}),
                ("fast cruise 0.8", dict(cruise_velocity=0.8), {}),
                ("slow leader 0.3", {}, dict(leader_velocity=0.3)),
                ("fast leader 0.7", dict(cruise_velocity=0.8), dict(leader_velocity=0.7))]
    rows = []
    for name, p, s in variants:
        for delay in np.arange(0.0, 14.0, 2.0):            # 7 light timings over one cycle
            sc = Scenario(task=3, T=300.0, light_delay=float(delay), seed=int(delay * 10),
                          params=replace(base, **p), **s)
            r = run(sc)
            rows.append((name, delay, r))
            print(f"{name:18s} delay {delay:4.1f} s | " + describe(sc, r), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", help="save a plot of one Task 3 run here")
    ap.add_argument("--no-sweep", action="store_true")
    args = ap.parse_args()

    print("== one run per task (400 s, default settings) ==")
    for task in (1, 2, 3):
        sc = Scenario(task=task)
        print(describe(sc, run(sc)), flush=True)

    print("\n== leader goes silent at t = 100 s (task 1) ==")
    r = run(Scenario(task=1, T=130.0, leader_silent_at=100.0), keep_log=True)
    lg = r['log']
    after = lg['t'] > 103
    print(f"follower mode afterwards: {set(lg['mode'][after])}, speed at the end "
          f"{lg['vb'][-1]:.2f} m/s, min gap {r['min_gap']:.2f} m")

    if not args.no_sweep:
        print("\n== sweep: task 3, 8 settings x 7 light timings (300 s each) ==")
        rows = sweep()
        bad = [(n, d) for n, d, r in rows
               if r['entries']['leader'] or r['entries']['follower'] or r['min_gap'] < 0.3]
        print(f"\n{len(rows)} runs, {len(bad)} with a non-green entry or a gap below 0.3 m: {bad}")
        print(f"smallest gap over all runs: {min(r['min_gap'] for _, _, r in rows):.2f} m")
        print(f"follower stopped at a light on its own: {sum(r['alone_stops'] for _, _, r in rows)} times")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        r = run(Scenario(task=3, T=300.0), keep_log=True)
        lg = r['log']
        fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
        ax[0].plot(lg['t'], lg['gap'], color='k', lw=1, label='gap')
        ax[0].plot(lg['t'], lg['dgap'], '--', lw=1, label='desired gap')
        ax[0].axhline(0.3, color='r', ls=':', label='min_gap')
        ax[0].set_ylim(0, 6); ax[0].set_ylabel('gap [m]'); ax[0].legend(fontsize=8)
        ax[1].plot(lg['t'], lg['va'], color='dimgray', label='leader')
        ax[1].plot(lg['t'], lg['vb'], color='royalblue', label='follower')
        ax[1].set_ylabel('speed [m/s]'); ax[1].set_xlabel('time [s]'); ax[1].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(args.plot, dpi=110)
        print("plot:", args.plot)


if __name__ == '__main__':
    main()
