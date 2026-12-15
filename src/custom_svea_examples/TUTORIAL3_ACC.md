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
