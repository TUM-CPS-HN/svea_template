#! /usr/bin/env python3
"""Closed-loop eco-drive simulation (no ROS needed).

    python3 eco_drive_sim.py [output_dir]

What is simulated
-----------------
* The car: simple bicycle model (same idea as custom_svea_core/models/bicycle.py),
  steered along the Floor 2 lap with pure pursuit. Its speed follows the
  planner's speed, with a small correction if it falls behind/ahead of the plan.
* The traffic lights: they behave like scripts/traffic_light.py, including that
  they only check the clock 10 times a second (so each phase runs a bit long).
* The planner: every 2 s it re-plans from the car's ACTUAL position and speed
  and the lights' CURRENT state and time left, just like a ROS node would.
* A safety monitor: every 0.02 s it checks that whenever any part of the car is
  on a light's position, that light is green.

For comparison it also runs the OLD behaviour (constant 0.8 m/s, lights ignored).
"""

import math
import os
import sys
import time
from dataclasses import replace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Polygon
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from custom_svea_examples.eco_planner import (  # noqa: E402
    Light, PlannerConfig, green_windows, plan, safety_net, RED_TIME, YELLOW_TIME, GREEN_TIME)
from custom_svea_examples.lap_path import LapPath  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "."

SIM_DT = 0.02          # [s] simulation step
REPLAN_EVERY = 2.0     # [s]
LOOKAHEAD_LIGHTS = 15.0  # [m] only plan for lights this close
WHEELBASE = 0.32       # [m] (bicycle.py)
MAX_STEER = math.radians(40)
ESC_TAU = 0.1          # [s] speed response lag (bicycle.py)

CFG = PlannerConfig(horizon=30.0, w_time=0.01)

WAYPOINTS = [[-0.38, 0.96], [15.0, -2.69], [18.13, 10.64], [3.22, 14.32]]
LIGHT_SETUP = [  # name, map position, state at t=0, seconds left at t=0
    ("light_a", (3.34, 0.90), "Rd", 3.0),
    ("light_b", (16.6, 4.0), "Gr", 2.0),
    ("light_c", (10.7, 12.5), "YR", 1.0),
    ("light_d", (1.4, 7.6), "YG", 1.0),
]


# ------------------------------------------------------- simulated light --

class SimLight:
    """Copy of traffic_light.py's timing logic."""
    NEXT = {'Rd': 'YG', 'YG': 'Gr', 'Gr': 'YR', 'YR': 'Rd'}
    DUR = {'Rd': RED_TIME, 'YG': YELLOW_TIME, 'Gr': GREEN_TIME, 'YR': YELLOW_TIME}

    def __init__(self, name, s, state, time_left):
        self.name, self.s, self.state = name, s, state
        self.t0 = time_left - self.DUR[state]     # when this phase began
        self.time_left = time_left

    def tick(self, now):
        """Called at 10 Hz like the ROS node's timer."""
        self.time_left = self.t0 + self.DUR[self.state] - now
        if self.time_left <= 0:
            self.state = self.NEXT[self.state]
            self.t0 = now                          # starts at the tick -> small delay
            self.time_left = self.DUR[self.state]


# ------------------------------------------------------------ simulation --

def project_near(path, x, y, s_prev):
    """Arc length closest to (x, y), searching near the previous value."""
    cand = np.arange(s_prev - 0.5, s_prev + 1.5, 0.01)
    px, py = path.xy(cand)
    return float(cand[np.argmin((px - x) ** 2 + (py - y) ** 2)])


def run(path, s_start, goal, use_planner=True, constant_speed=0.8,
        latency=None, use_guard=False, light_setup=None):
    """latency: function returning how late (s) each plan arrives, like a slow
    or overloaded computer; None = plans arrive at once.
    use_guard: apply eco_planner.safety_net to every speed command."""
    lights = []
    for name, (lx, ly), state, left in (light_setup or LIGHT_SETUP):
        s = path.project(lx, ly)
        if s < s_start:
            s += path.length
        lights.append(SimLight(name, s, state, left))

    x, y = path.xy(s_start)
    yaw = float(path.yaw(s_start))
    v, s_car, t = 0.0, s_start, 0.0
    current, plan_t0, next_replan, next_tick = None, 0.0, 0.0, 0.0
    pending = None                 # (time it arrives, plan, time it was made)
    n_clear = 0
    n_plans, n_failed, solve_time = 0, 0, 0.0
    log = {k: [] for k in ["t", "x", "y", "yaw", "v", "v_cmd", "s"]}
    log["states"] = []
    violations = []

    while t < 200.0:
        # lights update at 10 Hz
        if t >= next_tick - 1e-9:
            for l in lights:
                l.tick(t)
            next_tick += 0.1

        # a slow plan arrives
        if pending is not None and t >= pending[0]:
            current, plan_t0 = pending[1], pending[2]
            pending = None

        # re-plan from the real situation
        replan_now = use_planner and t >= next_replan - 1e-9
        if replan_now:
            next_replan += REPLAN_EVERY
        if replan_now and pending is None:     # busy with a slow plan: skip, like the node
            near = [Light(l.s, green_windows(l.state, l.time_left), l.name)
                    for l in lights if 0 < l.s - s_car <= LOOKAHEAD_LIGHTS]
            stop = goal - s_car <= 0.6 * CFG.v_max * CFG.horizon
            t1 = time.time()
            p = plan(s_car, v, goal, near, replace(CFG, stop_at_goal=stop),
                     speed_limit=path.speed_limit)
            solve_time += time.time() - t1
            n_plans += 1
            if p is not None:
                delay = latency() if latency else 0.0
                if delay <= 0:
                    current, plan_t0 = p, t
                else:
                    pending = (t + delay, p, t)      # computer busy: arrives late
            else:
                n_failed += 1          # keep following the previous plan

        # speed command
        if use_planner:
            if current is None:
                v_cmd = 0.0
            else:
                tp = t - plan_t0
                v_cmd = current.speed_at(tp) + 0.5 * (np.interp(tp, current.t, current.s) - s_car)
                v_cmd = float(np.clip(v_cmd, 0.0, CFG.v_max))
        else:
            v_cmd = constant_speed
        if use_guard:
            v_cmd, mode = safety_net(s_car, v, v_cmd,
                                     [(l.s, l.state, l.time_left) for l in lights],
                                     CFG, v_boost=CFG.v_max)
            n_clear += mode == "clear"

        # steering: pure pursuit to a point ahead on the path
        ld = 0.5 + 0.4 * v
        tx, ty = path.xy(s_car + ld)
        alpha = math.atan2(ty - y, tx - x) - yaw
        steer = float(np.clip(math.atan2(2 * WHEELBASE * math.sin(alpha), ld),
                              -MAX_STEER, MAX_STEER))

        # car model (bicycle + speed lag)
        a = float(np.clip((v_cmd - v) / ESC_TAU, -2.0, 2.0))
        x += v * math.cos(yaw) * SIM_DT
        y += v * math.sin(yaw) * SIM_DT
        yaw += v / WHEELBASE * math.tan(steer) * SIM_DT
        v = max(0.0, v + a * SIM_DT)
        s_car = project_near(path, x, y, s_car)

        # safety monitor: any part of the car on a light that isn't green?
        for l in lights:
            if l.s - CFG.car_front <= s_car <= l.s + CFG.car_rear and l.state != 'Gr':
                violations.append((round(t, 2), l.name, l.state))

        for k, val in zip(["t", "x", "y", "yaw", "v", "v_cmd", "s"],
                          [t, x, y, yaw, v, v_cmd, s_car]):
            log[k].append(val)
        log["states"].append([l.state for l in lights])

        t += SIM_DT
        if s_car >= goal - 0.05 and v < 0.02:
            break
        if not use_planner and s_car >= goal - 0.05:
            break

    log = {k: np.array(v_) for k, v_ in log.items()}
    # events: count each time the car newly ends up on a non-green light
    events, prev = [], set()
    for t_, name, st in violations:
        key = (name, round(t_ / SIM_DT))
        if (name, round(t_ / SIM_DT) - 1) not in prev:
            events.append((t_, name, st))
        prev.add(key)
    return dict(log=log, lights=lights, violations=violations, events=events,
                n_clear=n_clear, n_plans=n_plans,
                n_failed=n_failed, solve_time=solve_time,
                energy=float(np.sum(np.diff(log["v"]) ** 2) / SIM_DT))


def summarise(title, r):
    log = r["log"]
    print(f"\n== {title}")
    print(f"   lap time {log['t'][-1]:.1f} s, top speed {log['v'].max():.2f} m/s, "
          f"energy sum(a^2)dt = {r['energy']:.3f}")
    if r["n_plans"]:
        print(f"   re-planned {r['n_plans']} times ({r['n_failed']} kept the old plan), "
              f"avg solve {1000 * r['solve_time'] / r['n_plans']:.0f} ms")
    if r["violations"]:
        bad = {}
        for t_, name, st in r["violations"]:
            bad.setdefault(name, []).append((t_, st))
        for name, ev in bad.items():
            print(f"   !! on {name} while NOT green: t={ev[0][0]:.1f}-{ev[-1][0]:.1f} s "
                  f"(state {', '.join(sorted({e[1] for e in ev}))})")
    else:
        print("   SAFE: the car was never on a light unless it was green")


# ------------------------------------------------------------------ plots --

def plot_timeline(r, fname, title):
    log, lights = r["log"], r["lights"]
    fig, ax = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True)
    ax[0].plot(log["t"], log["s"], "k", lw=1.5, label="car position")
    states = log["states"]
    for i, l in enumerate(lights):
        col = np.array([{'Gr': 'green', 'Rd': 'red'}.get(st, 'orange') for st in states[:, i]])
        ax[0].scatter(log["t"][::10], np.full(len(log["t"][::10]), l.s), c=col[::10],
                      s=6, marker="s")
        ax[0].text(log["t"][-1] + 1, l.s, l.name, va="center", fontsize=8)
        ax[0].axhspan(l.s - CFG.car_rear, l.s + CFG.car_front, color="grey", alpha=0.08)
    for t_, name, st in r["violations"][::25]:
        ax[0].plot(t_, next(l.s for l in lights if l.name == name), "rx", ms=8)
    ax[0].set_ylabel("position along lap [m]")
    ax[0].set_title(title + "  (coloured dots = light colour over time)")
    ax[1].plot(log["t"], log["v"], label="actual speed")
    ax[1].plot(log["t"], log["v_cmd"], "--", lw=0.8, label="commanded speed")
    ax[1].set_ylabel("speed [m/s]"); ax[1].set_xlabel("time [s]"); ax[1].legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, fname), dpi=110)
    plt.close(fig)


def animate(path, r, fname, every=0.5):
    log, lights = r["log"], r["lights"]
    step = int(round(every / SIM_DT))
    idx = np.arange(0, len(log["t"]), step)
    color = {'Gr': 'green', 'Rd': 'red', 'YG': 'gold', 'YR': 'orange'}

    fig, (axm, axv) = plt.subplots(1, 2, figsize=(12, 5.5),
                                   gridspec_kw={"width_ratios": [1.2, 1]})
    axm.plot(path.x, path.y, color="lightgrey", lw=6, zorder=0)
    axm.set_aspect("equal"); axm.set_xticks([]); axm.set_yticks([])
    dots = []
    for l in lights:
        lx, ly = path.xy(l.s)
        dots.append(axm.plot(lx, ly, "o", ms=14, mec="k")[0])
        axm.annotate(l.name, (lx, ly), xytext=(10, 10), textcoords="offset points")
    trail, = axm.plot([], [], color="tab:blue", lw=1.5)
    car = Polygon(np.zeros((4, 2)), closed=True, color="tab:blue", zorder=5)
    axm.add_patch(car)
    title = axm.set_title("")

    axv.set_xlim(0, log["t"][-1]); axv.set_ylim(0, 1.1)
    axv.set_xlabel("time [s]"); axv.set_ylabel("speed [m/s]")
    vline, = axv.plot([], [], color="tab:blue")

    def frame(k):
        i = idx[k]
        x, y, yaw = log["x"][i], log["y"][i], log["yaw"][i]
        c, s_ = math.cos(yaw), math.sin(yaw)
        corners = [(CFG.car_front, 0.15), (CFG.car_front, -0.15),
                   (-CFG.car_rear, -0.15), (-CFG.car_rear, 0.15)]
        car.set_xy([(x + c * a - s_ * b, y + s_ * a + c * b) for a, b in corners])
        trail.set_data(log["x"][:i + 1], log["y"][:i + 1])
        for d, st in zip(dots, log["states"][i]):
            d.set_markerfacecolor(color[st])
        vline.set_data(log["t"][:i + 1], log["v"][:i + 1])
        title.set_text(f"t = {log['t'][i]:5.1f} s    speed = {log['v'][i]:.2f} m/s")
        return [car, trail, vline, title, *dots]

    anim = FuncAnimation(fig, frame, frames=len(idx), blit=False)
    anim.save(os.path.join(OUT, fname), writer=PillowWriter(fps=10))
    plt.close(fig)


# ------------------------------------------------------------------- main --

def stress_test(path, s_start, goal, n_seeds=10):
    """Random light timings x slow planner, with and without the safety net."""
    import random
    rng = random.Random(1)
    setups = []
    for _ in range(n_seeds):
        setup = []
        for name, pos, _, _ in LIGHT_SETUP:
            st = rng.choice(['Rd', 'YG', 'Gr', 'YR'])
            setup.append((name, pos, st, rng.uniform(0.2, SimLight.DUR[st])))
        setups.append(setup)
    configs = [("plans on time,       no safety net", None, False),
               ("plans 0.3-3.5 s late, no safety net", lambda: rng.uniform(0.3, 3.5), False),
               ("plans 0.3-3.5 s late, safety net ON", lambda: rng.uniform(0.3, 3.5), True)]
    configs += [("NO planner, 0.8 m/s, no safety net  ", "const", False),
                ("NO planner, 0.8 m/s, safety net ON  ", "const", True)]
    print(f"\n== Stress test: {n_seeds} random light timings x 4 lights each")
    for label, lat, guard in configs:
        ev, clears, crossings, laps = 0, 0, 0, []
        for setup in setups:
            if lat == "const":
                r = run(path, s_start, goal, use_planner=False, constant_speed=0.8,
                        use_guard=guard, light_setup=setup)
            else:
                r = run(path, s_start, goal, latency=lat, use_guard=guard, light_setup=setup)
            ev += len(r["events"]); clears += r["n_clear"]; crossings += 4
            laps.append(r["log"]["t"][-1])
        print(f"   {label}: {ev} bad crossings of {crossings}, "
              f"avg lap {np.mean(laps):.1f} s" + (f", 'clear' boosts {clears}" if guard else ""))


if __name__ == "__main__":
    path = LapPath(WAYPOINTS, corner_radius=0.8, v_max=CFG.v_max, a_lat_max=0.5)
    s_start = path.project(-0.38 + 0.97, 0.96 - 0.23)
    goal = s_start + path.length - 0.5
    if "--stress" in sys.argv:
        n = sys.argv[sys.argv.index("--stress") + 1:]
        stress_test(path, s_start, goal, n_seeds=int(n[0]) if n and n[0].isdigit() else 10)
        sys.exit(0)

    old = run(path, s_start, goal, use_planner=False)
    summarise("OLD: constant 0.8 m/s, ignores lights", old)

    new = run(path, s_start, goal, use_planner=True)
    summarise("NEW: eco planner, re-planning every 2 s", new)

    plot_timeline(old, "sim_old_timeline.png", "Old behaviour (constant speed)")
    plot_timeline(new, "sim_new_timeline.png", "Eco planner")
    animate(path, new, "sim_eco_drive.gif")
    print(f"\nPlots and animation written to {os.path.abspath(OUT)}")
