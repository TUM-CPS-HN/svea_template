# Tutorial 3: Adaptive Cruise Control - our solution

Two SVEA cars drive the same Floor 2 lap. `svea_a` (the **leader**) drives
normally; `svea_b` (the **follower**) chooses its speed from the gap to the
leader every 50 ms, and must never hit the leader or run a red light.

## What the tutorial asks, in short

| Task | What to build | Where it is |
|---|---|---|
| 1 | Follower that keeps a safe, speed-dependent gap; all gains are parameters; safe behaviour if the leader goes silent | `scripts/acc_follower.py` + `custom_svea_examples/acc.py` |
| 1 | Launch file with two cars on the same `points` | `launch/acc.launch.py` |
| 2 | Leader that stops on red / yellow-red and goes on green | `scripts/traffic_pure_pursuit.py` + `custom_svea_examples/leader_speed.py` |
| 3 | Follower that obeys the lights **on its own**; lights win over the spacing law | `obey_lights` in `acc_follower.py`, rule in `custom_svea_examples/traffic_rules.py` |

## How to run it

```bash
# in the container (util/run), after colcon build:
ros2 launch custom_svea_examples acc.launch.py task:=1   # stock leader, no lights
ros2 launch custom_svea_examples acc.launch.py task:=2   # leader obeys 4 lights, follower only watches
ros2 launch custom_svea_examples acc.launch.py task:=3   # both obey the lights
```

Open Foxglove, connect to `ws://localhost:8765` and import `foxglove/ACC.json`
(gap vs desired gap, both speeds, a red/green safety light per car, status lines).

Useful launch arguments: `leader_velocity`, `cruise_velocity`, `time_headway`,
`standstill_gap`, `k_gap`, `max_closing_speed`, `leader_timeout`,
`timeout_velocity`, `light_delay` (shifts the light timing, for the Task 3
"leader gets through, follower doesn't" test), `spacing`.

Tests and the fast simulation need no ROS:

```bash
python3 -m pytest src/custom_svea_examples/tests/
python3 src/custom_svea_examples/scripts/acc_sim.py
```

## The design (and why)

### Measuring the gap
Both cars are projected onto the lap (`LapPath`, rounded corners), so the
gap is the distance **along the road** from the follower's front bumper to the
leader's rear bumper (car length 0.7 m). A straight-line distance would be too
short in corners. On a closed lap the gap is taken modulo the lap length;
a leader slightly behind our centre counts as an overlap (negative gap), not
"a lap ahead".

### The control law: constant time gap
```
d_des = d0 + h * v                       d0 = 0.6 m, h = 1.0 s
e     = gap - d_des
v_acc = v + k_rel (v_lead - v) + min(k_gap * e, v_close_max)    k_rel = 1, k_gap = 0.5 1/s, v_close_max = 0.3 m/s
v_acc = min(v_acc, cruise)               cruise = 0.6 m/s
```
* **Steady cruise when the leader is far:** the `min(.., cruise)` is the set speed.
* **Close big gaps smoothly:** the gap term is capped at 0.3 m/s above the leader's speed.
* **React to the closing speed:** `(v_lead - v)` lowers the speed as soon as the
  gap starts to shrink, before it is small.
* **Speed-dependent gap:** `h * v`, like the "2-second rule"; at 0.5 m/s the
  follower settles 1.1 m behind. The gap settles in about `(1 + k_gap h) / k_gap = 3 s`.

### Safety layers (they always win)
1. **Collision limit** `v_safe`: the fastest speed from which the follower can
   still stop `min_gap = 0.3 m` behind the leader, if the leader brakes at
   2 m/s² right now and we react after 0.3 s and brake at 0.8 m/s².
2. **Lights (Task 3):** `TrafficLights` (the Tutorial 2 safety net, shared by both
   cars) only lets a car onto a light if it will be green when the car arrives
   **and** the whole car can get past before green ends (0.8 s margin). Otherwise
   the speed is capped so the car stops 0.2 m before the light. A car already on
   a light that is about to change speeds up to clear it, but never above `v_safe`.
   Silent lights count as red.
3. **Leader timeout:** no leader odometry for 1 s means we assume it stopped where
   we last saw it, and slow to `timeout_velocity` (0 = stop).

### Smoothness and speed tracking
The speed reference may change by at most +0.4 / −0.8 m/s² (`SpeedRamp`); only a
hard limit (collision, red light) may brake harder, up to 2 m/s². A PI loop
(`SpeedPI`) makes the car actually reach the reference: the SVEA and its
simulator only reach 1/1.27 ≈ 79 % of the commanded speed.

## Results

### In the ROS simulator (`acc.launch.py`, Floor 2 lap, 57 m)

| Run | Leader on a non-green light | Follower on a non-green light | Smallest gap | Gap error while following |
|---|---|---|---|---|
| Task 1, 150 s | (no lights) | (no lights) | 0.88 m | mean 0.02 m, max 0.14 m |
| Task 2, 220 s | 0 | 0 (it was lucky: it does not look) | 0.66 m | mean 0.23 m (from 30 s on) |
| Task 1, `leader_velocity:=0.3`, leader's launch killed at 112 s | (no lights) | (no lights) | 0.53 m | mean 0.01 m before the kill |
| Task 3, `light_delay:=0`, 300 s | 0 | 0 (stopped on its own 8×) | 1.08 m | not meaningful: mostly catching up after a split (see below) |
| Task 3, `light_delay:=2.5`, 300 s | 0 | 0 (stopped on its own 7×) | 1.10 m | same |
| Task 3, `light_delay:=5`, 300 s | 0 | 0 (stopped on its own 8×) | 0.89 m | same |
| Task 3, `light_delay:=8`, 300 s | 0 | 0 (stopped on its own 8×) | 0.68 m | same |

![Task 1 in the ROS simulator](docs/tutorial3/ros_task1.png)
![Task 2 in the ROS simulator](docs/tutorial3/ros_task2.png)
![Task 3 in the ROS simulator (light_delay 0)](docs/tutorial3/ros_task3.png)

* **Task 1:** after catching up (≈ 25 s) the follower sits 1.0 m behind a leader at
  0.41 m/s (desired gap 0.6 + 1.0·0.41 = 1.01 m). The gap we measure agrees with
  the gap computed afterwards from both odometries to 4 mm.
* **Slower leader, then leader killed** (safety checklist): with
  `leader_velocity:=0.3` the stock leader drives 0.25 m/s and the follower
  settles at 0.85 m (wants 0.6 + 1.0·0.25). We then killed every `/svea_a`
  process. 1.2 s after its last message the follower switched to
  "leader lost" and stopped, 0.55 m behind where the leader was last seen.
* **Task 2:** the leader stops at the lights; the follower brakes behind it
  (gap down to 0.66 m = standstill gap) and leaves again with it.
* **Task 3:** see the light-timing runs above. "Stopped on its own" counts the stops
  where the follower waited at a light while the leader drove on: the
  scenario the tutorial asks to test deliberately. It is common because green
  lasts only 5 s: standing behind the leader at red, the follower needs about
  5 s to get its rear bumper past the light, and our rule wants 0.8 s to spare,
  so the pair usually splits and the follower catches up at cruise speed
  afterwards (the sawtooth gap in the plot).

### Many more cases: `scripts/acc_sim.py` (same code, no ROS)

Default settings, 400 s:

| Task | Leader on non-green | Follower on non-green (on red) | Smallest gap | Mean gap error |
|---|---|---|---|---|
| 1 | n/a | n/a | 0.86 m | 0.02 m |
| 2 | 0 | **11 (1)** | 0.61 m | 0.05 m |
| 3 | 0 | 0 | 0.98 m | 0.34 m |

![Task 3 in acc_sim.py](docs/tutorial3/sim_task3.png)

Task 2's follower only follows, so it rolls onto lights the leader got
through just in time: exactly why Task 3 exists.

Sweep, Task 3, 8 settings × 7 light timings (0, 2, ..., 12 s over the 14 s
cycle), 300 s each = 56 runs: **0 non-green entries by either car, smallest
gap 0.61 m** (`min_gap` is 0.3 m).

| Setting | Smallest gap over 7 timings | Mean gap error |
|---|---|---|
| defaults (h = 1.0 s, k_gap = 0.5, cruise 0.6, leader 0.5) | 0.75 m | 0.26–0.35 m |
| h = 0.6 s | 0.68 m | 0.34–0.44 m |
| h = 1.5 s | 0.81 m | 0.22–0.30 m |
| k_gap = 0.3 | 0.88 m | 0.36–0.44 m |
| k_gap = 1.0 | 0.67 m | 0.22–0.32 m |
| cruise 0.8 | 0.62 m | 0.27–0.33 m |
| leader 0.3 m/s | 0.61 m | 0.07–0.08 m |
| leader 0.7 m/s, cruise 0.8 | 0.61 m | never close again in 6 of 7 runs |

What we learned:
* The follower adapts to the leader's speed (0.3 / 0.5 / 0.7 m/s) with the same gains.
* A shorter time gap or a stiffer `k_gap` brings the cars closer while driving,
  but the smallest gap is always reached standing at a light (the 0.6 m
  standstill gap), never near `min_gap` = 0.3 m.
* `cruise_velocity` must be clearly above the leader's speed, or a follower that
  was split off by a light never catches up again (last row).
* Leader goes silent (odometry stops): the follower switches to "leader lost" after
  `leader_timeout` = 1 s and stops (`timeout_velocity` = 0), here as in ROS.
