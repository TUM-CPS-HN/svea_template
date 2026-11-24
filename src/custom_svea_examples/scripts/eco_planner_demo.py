#! /usr/bin/env python3
"""Try the eco-drive planner without ROS and save plots.

    python3 eco_planner_demo.py [output_dir]

Part 1  Task 1     one light on a straight leg + time-vs-energy comparison
Part 2  Bonus A    two lights on the same straight leg
Part 3  Bonus B    the whole Floor 2 lap (curves) with a light on every leg

For every plan we CHECK the result: the time the car's body is on the light's
position (front bumper reaches it -> rear bumper leaves it) must lie inside a
real green phase.
"""

import os
import sys
import time
from dataclasses import replace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from custom_svea_examples.eco_planner import (  # noqa: E402
    Light, PlannerConfig, green_windows, plan)
from custom_svea_examples.lap_path import LapPath  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "."

# Mass of the car: NOT found in the repo. Put the real value here (kg) to get
# energy in joules. None = only report sum(a^2)*dt.
MASS_KG = None

CFG = PlannerConfig(mass_kg=MASS_KG)


# ---------------------------------------------------------------- helpers --

def time_at(p, s_value):
    """First time the planned position reaches s_value."""
    i = np.searchsorted(p.s, s_value - 1e-6)
    return float(p.t[min(i, len(p.t) - 1)])


def check(p, lights, cfg):
    """True if, for every light, the car is on it only during green."""
    results = []
    for l in lights:
        enter = time_at(p, l.s - cfg.car_front)     # front bumper reaches light
        leave = time_at(p, l.s + cfg.car_rear)      # rear bumper passes light
        ok = any(g0 <= enter and leave <= g1 for g0, g1 in l.windows)
        results.append((l.name, enter, leave, ok))
    return results


def energy_text(p):
    j = f", {p.energy_J:.2f} J" if p.energy_J is not None else ""
    return f"sum(a^2)dt = {p.energy:.3f}{j}"


def three_axes(title):
    fig, ax = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    ax[0].set_title(title)
    ax[0].set_ylabel("position s [m]")
    ax[1].set_ylabel("speed v [m/s]")
    ax[2].set_ylabel("accel a [m/s²]")
    ax[2].set_xlabel("time [s]")
    return fig, ax


def draw_plan(ax, p, label=None, color=None):
    ax[0].plot(p.t, p.s, label=label, color=color)
    ax[1].plot(p.t, p.v, color=color)
    ax[2].plot(p.t, p.a_full, color=color)


def draw_lights(ax, lights, t_end, colors=("tab:red", "tab:purple", "tab:brown", "tab:olive")):
    """Each light: dashed line at its position, green bars where it's green."""
    for i, l in enumerate(lights):
        c = colors[i % len(colors)]
        ax[0].axhline(l.s, color=c, ls="--", lw=0.8)
        for g0, g1 in l.windows:
            if g0 < t_end:
                ax[0].plot([g0, min(g1, t_end)], [l.s, l.s], color="green", lw=6, alpha=0.5,
                           solid_capstyle="butt")
        ax[0].text(t_end, l.s, f" {l.name}", va="center", color=c, fontsize=8)


def report(title, p, lights):
    print(f"\n== {title}")
    if p is None:
        print("   no feasible plan")
        return
    print(f"   arrive {p.arrival_time:.1f} s, max speed {p.v.max():.2f} m/s, {energy_text(p)}")
    for name, enter, leave, ok in check(p, lights, CFG):
        print(f"   {name}: car on light {enter:5.1f}-{leave:5.1f} s   "
              f"{'OK (green)' if ok else '!! NOT GREEN !!'}")


# ======================================================= Part 1: Task 1 ====
light = Light(s=5.0, windows=green_windows("Rd", 4.0), name="light_a")
p = plan(0.0, 0.4, 9.0, [light], CFG)
report("Task 1: one light at 5 m, red with 4 s left", p, [light])
fig, ax = three_axes("Task 1: one light (green bars = when the light is green)")
draw_plan(ax, p)
draw_lights(ax, [light], CFG.horizon)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "1_task1.png"), dpi=110)

# other light timings
for state, left in [("Rd", 1.0), ("Gr", 4.0), ("Gr", 1.0), ("YR", 1.0), ("YG", 1.5)]:
    l = Light(5.0, green_windows(state, left), "light_a")
    report(f"Task 1: light {state} with {left:g} s left", plan(0.0, 0.4, 9.0, [l], CFG), [l])

# time vs energy
print("\n== Time vs energy (Task 1 case)")
print(f"   {'w_time':>7} {'arrive':>7}  energy")
fig, ax = three_axes("Caring more about time (w_time) costs more energy")
for w in [0.002, 0.01, 0.02, 0.1, 0.5]:
    pw = plan(0.0, 0.4, 9.0, [light], replace(CFG, w_time=w))
    print(f"   {w:7.3f} {pw.arrival_time:6.1f}s  {energy_text(pw)}")
    draw_plan(ax, pw, label=f"w_time={w:g}: arrive {pw.arrival_time:.0f}s, E={pw.energy:.3f}")
draw_lights(ax, [light], CFG.horizon)
ax[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "2_time_vs_energy.png"), dpi=110)


# =============================================== Part 2: two lights ========
lights2 = [Light(4.0, green_windows("Rd", 2.0), "light_a"),
           Light(10.0, green_windows("Gr", 3.0), "light_b")]
t0 = time.time()
p2 = plan(0.0, 0.3, 14.0, lights2, CFG)
report(f"Bonus A: two lights on one leg (solved in {time.time() - t0:.1f} s)", p2, lights2)
fig, ax = three_axes("Bonus A: two lights on one straight leg")
draw_plan(ax, p2)
draw_lights(ax, lights2, CFG.horizon)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "3_two_lights.png"), dpi=110)


# =============================================== Part 3: whole lap =========
# Floor 2 corner points, same as launch/floor2.launch.py
WAYPOINTS = [[-0.38, 0.96], [15.0, -2.69], [18.13, 10.64], [3.22, 14.32]]
path = LapPath(WAYPOINTS, corner_radius=0.8, v_max=CFG.v_max, a_lat_max=0.5)

# car starts 1 m into the first leg; goal = one full lap later
s_start = path.project(-0.38 + 0.97, 0.96 - 0.23)
goal = s_start + path.length - 0.5

# one light per leg: light_a where the tutorial puts it, others mid-leg,
# each at a different point in its cycle
light_spots = [("light_a", (3.34, 0.90), "Rd", 3.0),
               ("light_b", (16.6, 4.0), "Gr", 2.0),
               ("light_c", (10.7, 12.5), "YR", 1.0),
               ("light_d", (1.4, 7.6), "YG", 1.0)]
lap_cfg = replace(CFG, horizon=110.0, w_time=0.01)
lap_lights = []
for name, (x, y), state, left in light_spots:
    s = path.project(x, y)
    if s < s_start:
        s += path.length                 # this light comes later in the lap
    lap_lights.append(Light(s, green_windows(state, left, until=lap_cfg.horizon), name))

t0 = time.time()
p3 = plan(s_start, 0.0, goal, lap_lights, lap_cfg, speed_limit=path.speed_limit)
report(f"Bonus B: whole lap {path.length:.1f} m, 4 lights "
       f"(solved in {time.time() - t0:.1f} s)", p3, lap_lights)

# speed limit check in corners
if p3 is not None:
    over = np.max(p3.v - path.speed_limit(p3.s))
    print(f"   worst speed above corner limit: {max(over, 0):.3f} m/s")

    fig, ax = three_axes("Bonus B: whole lap, one light per leg")
    draw_plan(ax, p3, label="planned speed")
    ax[1].plot(p3.t, path.speed_limit(p3.s), "k:", lw=1, label="speed limit (corners)")
    ax[1].legend(fontsize=8)
    draw_lights(ax, lap_lights, lap_cfg.horizon)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "4_lap_profile.png"), dpi=110)

    # map view: path coloured by planned speed, lights as dots
    fig, axm = plt.subplots(figsize=(8, 7))
    xs, ys = path.xy(p3.s)
    sc = axm.scatter(xs, ys, c=p3.v, cmap="viridis", s=8)
    plt.colorbar(sc, label="planned speed [m/s]")
    axm.plot(*np.array(WAYPOINTS + WAYPOINTS[:1]).T, "k:", lw=0.8, label="waypoints")
    for l in lap_lights:
        lx, ly = path.xy(l.s)
        axm.plot(lx, ly, "o", ms=12, mfc="none", mec="red", mew=2)
        axm.annotate(l.name, (lx, ly), textcoords="offset points", xytext=(8, 8))
    axm.plot(*path.xy(s_start), "k^", ms=10, label="start / goal")
    axm.set_aspect("equal"); axm.legend(); axm.set_title("Lap: planned speed on the map")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "5_lap_map.png"), dpi=110)

print(f"\nPlots written to {os.path.abspath(OUT)}")
