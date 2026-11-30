#! /usr/bin/env python3
"""Eco-drive simulation on Floor 2: the car laps the floor, a traffic light on
every leg, and the eco_drive node plans its speed so it only passes on green.

    ros2 launch custom_svea_examples eco_drive.launch.py

Then open Foxglove and connect to the foxglove_bridge (ws://localhost:8765).
"""
from better_launch import BetterLaunch, launch_this

MAP_NAME = "tum_d_floor2"

# name, x, y   (one light per leg of the lap)
LIGHTS = [
    ("light_a", 3.34, 0.90),
    ("light_b", 16.6, 4.0),
    ("light_c", 10.7, 12.5),
    ("light_d", 1.4, 7.6),
]
# seconds between starting each light, so they are not all in sync
LIGHT_STAGGER = [0.0, 4.0, 3.0, 5.0]


@launch_this
def main(
    is_sim: bool = True,
    use_foxglove: bool = True,
    initial_pose_x: float = 0.6,      # on the first leg of the lap
    initial_pose_y: float = 0.73,
    initial_pose_a: float = -0.23,
    points: list = [-0.38, 0.96, 15.0, -2.69, 18.13, 10.64, 3.22, 14.32],
    w_time: float = 0.01,
):
    bl = BetterLaunch()
    name = "svea_a" if is_sim else "self"

    if use_foxglove:
        bl.include("foxglove_bridge", "foxglove_bridge_launch.xml")

    bl.include("custom_svea_core", "svea_tum.launch.py",
               name=name,
               is_sim=is_sim,
               is_indoor=True,
               map_name=MAP_NAME,
               initial_pose_x=initial_pose_x,
               initial_pose_y=initial_pose_y,
               initial_pose_a=initial_pose_a)

    node_params = {
        "points": points,
        "light_names": [n for n, _, _ in LIGHTS],
        "light_positions": [c for _, x, y in LIGHTS for c in (x, y)],
        "is_sim": is_sim,
        "w_time": w_time,
    }
    if is_sim:
        node_params["localization/base_frame"] = f"{name}/base_link"

    with bl.group(name):
        bl.node("custom_svea_examples", "eco_drive.py",
                name="eco_drive",
                params=node_params)

    for (light, x, y), delay in zip(LIGHTS, LIGHT_STAGGER):
        bl.sleep(delay)
        bl.node("custom_svea_examples", "traffic_light.py",
                name=light,
                params={"name": light, "pos_x": x, "pos_y": y})
