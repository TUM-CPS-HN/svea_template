#! /usr/bin/env python3
"""Two-car Adaptive Cruise Control on Floor 2 (Tutorial 3), in simulation.

    ros2 launch custom_svea_examples acc.launch.py task:=1   # follower, no lights
    ros2 launch custom_svea_examples acc.launch.py task:=2   # leader obeys lights
    ros2 launch custom_svea_examples acc.launch.py task:=3   # both obey lights

Then open Foxglove, connect to ws://localhost:8765 and import the layout
foxglove/ACC.json.

What each task starts
---------------------
            leader (svea_a)               follower (svea_b)        lights
  task 1    pure_pursuit.py (stock)       acc_follower.py          none
  task 2    traffic_pure_pursuit.py       acc_follower.py,         4
                                          watches the lights only
  task 3    traffic_pure_pursuit.py       acc_follower.py,         4
                                          OBEYS the lights

Both cars get the SAME `points` (the same lap). The follower starts
`spacing` metres behind the leader on the last leg of the lap; from then on
only the ACC law keeps them apart.

This is the multi-vehicle pattern that floor2.launch.py already hints at
(its commented-out "svea_b"): one svea_tum.launch.py include per car, and
each car's nodes pushed into its own namespace with bl.group(name).
"""
import math

from better_launch import BetterLaunch, launch_this

MAP_NAME = "tum_d_floor2"

# name, x, y: one light per leg of the lap (same as eco_drive.launch.py)
LIGHTS = [
    ("light_a", 3.34, 0.90),
    ("light_b", 16.6, 4.0),
    ("light_c", 10.7, 12.5),
    ("light_d", 1.4, 7.6),
]
# seconds to wait before starting each light, so they are not in sync
LIGHT_STAGGER = [0.0, 4.0, 3.0, 5.0]


def pose_before_first_point(points, back):
    """(x, y, yaw) `back` metres before the first waypoint, on the leg that
    arrives there (the last leg of the lap), facing the driving direction.

    Why there? pure_pursuit.py always drives to points[0] first. A car
    placed on that last leg drives straight to it and then on around the lap.
    """
    xs, ys = points[0::2], points[1::2]
    ax, ay = xs[-1], ys[-1]                    # last waypoint
    bx, by = xs[0], ys[0]                      # first waypoint
    length = math.hypot(bx - ax, by - ay)
    dx, dy = (bx - ax) / length, (by - ay) / length   # unit driving direction
    return bx - back * dx, by - back * dy, math.atan2(dy, dx)


@launch_this
def main(
    task: int = 3,                  # 1, 2 or 3 (see the table above)
    use_foxglove: bool = True,
    points: list = [-0.38, 0.96, 15.0, -2.69, 18.13, 10.64, 3.22, 14.32],
    leader_start: float = 1.2,      # [m] leader's centre this far before points[0]
    spacing: float = 2.5,           # [m] follower's centre this far behind the leader's
    leader_velocity: float = 0.5,   # [m/s] the leader's cruise speed
    # --- the follower's ACC (see custom_svea_examples/acc.py) ---
    cruise_velocity: float = 0.6,
    time_headway: float = 1.0,
    standstill_gap: float = 0.6,
    k_gap: float = 0.5,
    max_closing_speed: float = 0.3,
    leader_timeout: float = 1.0,
    timeout_velocity: float = 0.0,
    # --- lights ---
    light_delay: float = 0.0,       # [s] extra wait before the first light starts
                                    #     (shifts every light's timing: try a few values)
):
    if task not in (1, 2, 3):
        raise ValueError(f"task must be 1, 2 or 3, not {task}")

    bl = BetterLaunch()
    leader, follower = "svea_a", "svea_b"
    use_lights = task >= 2
    light_names = [n for n, _, _ in LIGHTS]
    light_positions = [float(c) for _, x, y in LIGHTS for c in (x, y)]
    points = [float(p) for p in points]

    if use_foxglove:
        bl.include("foxglove_bridge", "foxglove_bridge_launch.xml")

    # ---- the two simulated cars ------------------------------------------------
    poses = {
        leader: pose_before_first_point(points, leader_start),
        follower: pose_before_first_point(points, leader_start + spacing),
    }
    for name, (x, y, yaw) in poses.items():
        bl.include("custom_svea_core", "svea_tum.launch.py",
                   name=name,
                   is_sim=True,
                   is_indoor=True,
                   # There is one global /map_server for everyone. Only the
                   # first car starts it; a second copy would fail with
                   # "Lifecycle transition ... failed" in the log.
                   use_map=(name == leader),
                   map_name=MAP_NAME,
                   initial_pose_x=x,
                   initial_pose_y=y,
                   initial_pose_a=yaw)

    # ---- the leader -------------------------------------------------------------
    with bl.group(leader):
        if task == 1:
            # Task 1: the unmodified pure pursuit from Tutorial 1
            bl.node("custom_svea_examples", "pure_pursuit.py",
                    name="pure_pursuit",
                    params={
                        "points": points,
                        "is_sim": True,
                        "target_velocity": float(leader_velocity),
                        "localization/base_frame": f"{leader}/base_link",
                    })
        else:
            # Tasks 2 and 3: our copy that obeys the lights
            bl.node("custom_svea_examples", "traffic_pure_pursuit.py",
                    name="traffic_pure_pursuit",
                    params={
                        "points": points,
                        "is_sim": True,
                        "target_velocity": float(leader_velocity),
                        "obey_lights": True,
                        "light_names": light_names,
                        "light_positions": light_positions,
                        "localization/base_frame": f"{leader}/base_link",
                    })

    # ---- the follower -----------------------------------------------------------
    with bl.group(follower):
        bl.node("custom_svea_examples", "acc_follower.py",
                name="acc_follower",
                params={
                    "points": points,
                    "is_sim": True,
                    # absolute topic: the LEADER's odometry, not our own
                    "leader_odom_topic": f"/{leader}/odometry/local",
                    "cruise_velocity": float(cruise_velocity),
                    "time_headway": float(time_headway),
                    "standstill_gap": float(standstill_gap),
                    "k_gap": float(k_gap),
                    "max_closing_speed": float(max_closing_speed),
                    "leader_timeout": float(leader_timeout),
                    "timeout_velocity": float(timeout_velocity),
                    "use_lights": use_lights,          # task 2: watch, task 3: obey
                    "obey_lights": task == 3,
                    "light_names": light_names,
                    "light_positions": light_positions,
                    "localization/base_frame": f"{follower}/base_link",
                })

    # ---- the lights (tasks 2 and 3) -------------------------------------------
    if use_lights:
        bl.sleep(float(light_delay))
        for (light, x, y), delay in zip(LIGHTS, LIGHT_STAGGER):
            bl.sleep(delay)
            bl.node("custom_svea_examples", "traffic_light.py",
                    name=light,
                    params={"name": light, "pos_x": x, "pos_y": y})
