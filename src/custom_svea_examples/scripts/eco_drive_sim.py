#! /usr/bin/env python3
"""Closed-loop eco-drive simulation (no ROS needed).

    python3 eco_drive_sim.py [output_dir]

What is simulated
-----------------
* The car: Bicycle4DWithESC dynamics (wheelbase 0.32 m, ESC lag 0.1 s), steered
  along the 4 Floor 2 corner waypoints using the exact straight-leg Pure Pursuit
  switching logic from pure_pursuit.py (0.55 m corner threshold, Lfc=0.6, k=0.1).
* The traffic lights: match scripts/traffic_light.py (10 Hz clock tick).
* The MPC planner: re-plans every 1 s along the unfolded 4-side perimeter s from
  the car's actual state and the lights' current state + time_left.
* Safety monitor: checks every 0.02 s that whenever any part of the car overlaps
  a light's position, that light is green.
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
    Light, PlannerConfig, green_windows, plan, RED_TIME, YELLOW_TIME, GREEN_TIME)
from custom_svea_examples.lap_path import LapPath  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "."

SIM_DT = 0.02                   # [s] simulation step
REPLAN_EVERY = 1.0              # [s] matches eco_drive.py
LOOKAHEAD_LIGHTS = 20.0         # [m] matches eco_drive.py
SWITCH_DIST = 0.55              # [m] matches pure_pursuit.py
PP_LFC = 0.6                    # [m] PurePursuitController.Lfc
PP_K = 0.1                      #     PurePursuitController.k
PP_L = 0.324                    # [m] PurePursuitController.L
WHEELBASE = 0.32                # [m] Bicycle4D.L
MAX_STEER = math.radians(40)
ESC_TAU = 0.1                   # [s] Bicycle4DWithESC.TAU

CFG = PlannerConfig(horizon=30.0, w_time=0.01)

WAYPOINTS = [[-0.38, 0.96], [15.0, -2.69], [18.13, 10.64], [3.22, 14.32]]
LIGHT_SETUP = [  # name, map position, state at t=0, seconds left at t=0
    ("light_a", (3.34, 0.90), "Rd", 3.0),
    ("light_b", (16.6, 4.0), "Gr", 2.0),
    ("light_c", (10.7, 12.5), "YR", 1.0),
    ("light_d", (1.4, 7.6), "YG", 1.0),
]


class SimLight:
    """Copy of traffic_light.py's timing logic."""
    NEXT = {'Rd': 'YG', 'YG': 'Gr', 'Gr': 'YR', 'YR': 'Rd'}
    DUR = {'Rd': RED_TIME, 'YG': YELLOW_TIME, 'Gr': GREEN_TIME, 'YR': YELLOW_TIME}

    def __init__(self, name, s, state, time_left):
        self.name, self.s, self.state = name, s, state
        self.t0 = time_left - self.DUR[state]
        self.time_left = time_left

    def tick(self, now):
        self.time_left = self.t0 + self.DUR[self.state] - now
        if self.time_left <= 0:
            self.state = self.NEXT[self.state]
            self.t0 = now
            self.time_left = self.DUR[self.state]


def run(path, x_init, y_init, yaw_init, goal, use_planner=True, constant_speed=0.5):
    s_start = path.project(x_init, y_init)
    lights = []
    for name, (lx, ly), state, left in LIGHT_SETUP:
        s = path.project(lx, ly)
        if s < s_start:
            s += path.length
        lights.append(SimLight(name, s, state, left))

    x, y, yaw = float(x_init), float(y_init), float(yaw_init)
    v, s_car, t = 0.0, s_start, 0.0

    # Pure Pursuit 4-corner segment state (starts on side 0 -> corner 1)
    side_idx, lap_count = 0, 0
    curr = 1
    goal_pt = np.array(WAYPOINTS[curr], dtype=float)
    seg_start = np.array([x, y], dtype=float)
    disp = goal_pt - seg_start
    seg_len = float(np.linalg.norm(disp))
    seg_dir = disp / seg_len

    current, plan_t0, next_replan, next_tick = None, 0.0, 0.0, 0.0
    n_plans, n_failed, solve_time = 0, 0, 0.0
    log = {k: [] for k in ["t", "x", "y", "yaw", "v", "v_cmd", "s"]}
    log["states"] = []
    violations = []

    while t < 200.0:
        if t >= next_tick - 1e-9:
            for l in lights:
                l.tick(t)
            next_tick += 0.1

        if use_planner and t >= next_replan - 1e-9:
            next_replan += REPLAN_EVERY
            near = [Light(l.s, green_windows(l.state, l.time_left), l.name)
                    for l in lights if 0 < l.s - s_car <= LOOKAHEAD_LIGHTS]
            stop = goal - s_car <= 0.6 * CFG.v_max * CFG.horizon
            t1 = time.time()
            p = plan(s_car, v, goal, near, replace(CFG, stop_at_goal=stop),
                     speed_limit=path.speed_limit)
            solve_time += time.time() - t1
            n_plans += 1
            if p is not None:
                current, plan_t0 = p, t
            else:
                n_failed += 1

        # Pure Pursuit 4-corner steering (exact pure_pursuit.py logic)
        pos = np.array([x, y], dtype=float)
        progress = max(0.0, float((pos - seg_start) @ seg_dir))
        if seg_len - progress <= min(SWITCH_DIST, seg_len / 2.0):
            prev_goal = goal_pt.copy()
            side_idx = curr
            if side_idx == 0:
                lap_count += 1
            curr = (side_idx + 1) % len(WAYPOINTS)
            goal_pt = np.array(WAYPOINTS[curr], dtype=float)
            seg_start = prev_goal
            disp = goal_pt - seg_start
            seg_len = float(np.linalg.norm(disp))
            seg_dir = disp / seg_len
            progress = max(0.0, float((pos - seg_start) @ seg_dir))

        lf = PP_LFC + PP_K * v
        target = seg_start + min(progress + lf, seg_len) * seg_dir
        alpha = math.atan2(target[1] - y, target[0] - x) - yaw
        steer = float(np.clip(math.atan2(2.0 * PP_L * math.sin(alpha) / lf, 1.0),
                              -MAX_STEER, MAX_STEER))

        # Speed command
        if use_planner:
            if current is None:
                v_cmd = 0.0
            else:
                tp = t - plan_t0
                v_plan = current.speed_at(tp)
                s_plan = float(np.interp(tp, current.t, current.s))
                v_ref = float(np.clip(v_plan + 0.5 * (s_plan - s_car), 0.0, CFG.v_max))
                v_cmd = 0.0 if (v_plan < 0.02 and v_ref < 0.03) else v_ref
        else:
            v_cmd = constant_speed

        # Bicycle4DWithESC dynamics
        a = float(np.clip((v_cmd - v) / ESC_TAU, -2.0, 2.0))
        x += v * math.cos(yaw) * SIM_DT
        y += v * math.sin(yaw) * SIM_DT
        yaw += v / WHEELBASE * math.tan(steer) * SIM_DT
        v = max(0.0, v + a * SIM_DT)
        s_car = max(s_car, path.project_on_side(x, y, side_idx, lap_count, SWITCH_DIST))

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
        if not use_planner and s_car >= goal:
            break

    log = {k: np.array(v_) for k, v_ in log.items()}
    return dict(log=log, lights=lights, violations=violations, n_plans=n_plans,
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
    ax[0].set_ylabel("position along 4-side lap [m]")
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
    closed = np.vstack([path.corners, path.corners[0]])
    axm.plot(closed[:, 0], closed[:, 1], color="lightgrey", lw=6, zorder=0)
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


if __name__ == "__main__":
    path = LapPath(WAYPOINTS, v_max=CFG.v_max, v_corner=0.5)
    x0, y0, yaw0 = 0.6, 0.73, -0.23
    s_start = path.project(x0, y0)
    goal = s_start + path.length - 0.5

    old = run(path, x0, y0, yaw0, goal, use_planner=False)
    summarise("OLD: constant 0.5 m/s Pure Pursuit, ignores lights", old)

    new = run(path, x0, y0, yaw0, goal, use_planner=True)
    summarise("NEW: 4-corner Pure Pursuit + 4-side MPC (re-planning every 1 s)", new)

    plot_timeline(old, "sim_old_timeline.png", "Old behaviour (constant speed)")
    plot_timeline(new, "sim_new_timeline.png", "4-corner Pure Pursuit + 4-side MPC")
    animate(path, new, "sim_eco_drive.gif")
    print(f"\nPlots and animation written to {os.path.abspath(OUT)}")
