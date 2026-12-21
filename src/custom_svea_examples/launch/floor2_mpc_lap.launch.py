#! /usr/bin/env python3
import math
from better_launch import BetterLaunch, launch_this

MAP_NAME = "tum_d_floor2"

# Superellipse geometry matching MPCLapController (n = 4)
LAP_XC = 9.11
LAP_YC = 5.82
LAP_THETA = -0.224
LAP_RX = 7.86
LAP_RY = 7.30
LAP_N = 4

# Define traffic lights by [name, angle_deg] where angle_deg is measured CCW
# from the path's local +x axis:
#   -90 deg = bottom corridor,  0 deg = right corridor,
#   +90 deg = top corridor,   180 deg = left corridor.
DEFAULT_TRAFFIC_LIGHTS = [
    ["light_a", -90.0],
    ["light_b", 0.0],
    ["light_c", 90.0],
    ["light_d", 180.0],
    ["light_e", 45.0],
    ["light_f", 60.0]
]


def angle_deg_to_lap_xy(angle_deg: float) -> tuple[float, float]:
    """Compute exact (x, y) on the superellipse at local polar angle angle_deg."""
    phi = math.radians(float(angle_deg))
    c_phi, s_phi = math.cos(phi), math.sin(phi)
    two_n = 2 * LAP_N
    r = ((c_phi / LAP_RX) ** two_n + (s_phi / LAP_RY) ** two_n) ** (-1.0 / two_n)
    u = r * c_phi
    v = r * s_phi
    ct, st = math.cos(LAP_THETA), math.sin(LAP_THETA)
    x = LAP_XC + ct * u - st * v
    y = LAP_YC + st * u + ct * v
    return round(x, 4), round(y, 4)


@launch_this
def main(
    is_sim: bool = True,
    use_foxglove: bool = True,
    initial_pose_x: float = -2.25,
    initial_pose_y: float = 0.89,
    initial_pose_a: float = -0.1,
    max_velocity: float = 0.7,
    traffic_lights: list = DEFAULT_TRAFFIC_LIGHTS,
):
    bl = BetterLaunch()

    # Resolve each entry: ["name", angle_deg] -> ["name", pos_x, pos_y]
    # (Also still accepts ["name", pos_x, pos_y] directly if 3 values are given)
    resolved_lights = []
    for item in traffic_lights:
        light_name = str(item[0])
        if len(item) == 2:
            pos_x, pos_y = angle_deg_to_lap_xy(item[1])
        else:
            pos_x, pos_y = float(item[1]), float(item[2])
        resolved_lights.append([light_name, pos_x, pos_y])

        bl.node(
            "custom_svea_examples",
            "traffic_light.py",
            name=light_name,
            params={
                "name": light_name,
                "pos_x": pos_x,
                "pos_y": pos_y,
                "alpha": 0.0,
                "wait_for_start": False,
            },
        )

    if not is_sim:
        # Start SVEA hardware + localization stack (starts Foxglove early and blocks
        # until AMCL, LiDAR, calibrated IMU, EKF, and live map -> self/odom TF are ready).
        bl.include(
            "custom_svea_core",
            "svea_tum.launch.py",
            is_sim=is_sim,
            use_foxglove=use_foxglove,
            map_name=MAP_NAME,
            initial_pose_x=initial_pose_x,
            initial_pose_y=initial_pose_y,
            initial_pose_a=initial_pose_a,
        )

        with bl.group("self"):
            bl.node(
                "custom_svea_examples",
                "mpc_lap_traffic.py",
                name="mpc_lap_traffic",
                params={
                    "is_sim": is_sim,
                    "max_velocity": max_velocity,
                    "traffic_lights": str(resolved_lights),
                },
            )

    if is_sim:
        INITIAL_POSES = {
            "svea_a": (initial_pose_x, initial_pose_y, initial_pose_a),
        }

        for idx, (name, (init_x, init_y, init_a)) in enumerate(INITIAL_POSES.items()):
            bl.include(
                "custom_svea_core",
                "svea_tum.launch.py",
                name=name,
                is_sim=is_sim,
                is_indoor=True,
                use_foxglove=(use_foxglove and idx == 0),
                map_name=MAP_NAME,
                initial_pose_x=init_x,
                initial_pose_y=init_y,
                initial_pose_a=init_a,
            )

            with bl.group(name):
                bl.node(
                    "custom_svea_examples",
                    "mpc_lap_traffic.py",
                    name="mpc_lap_traffic",
                    params={
                        "is_sim": is_sim,
                        "max_velocity": max_velocity,
                        "traffic_lights": str(resolved_lights),
                        "localization/base_frame": f"{name}/base_link",
                    },
                )
