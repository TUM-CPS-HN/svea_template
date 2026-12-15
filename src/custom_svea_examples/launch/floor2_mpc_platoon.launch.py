#! /usr/bin/env python3
import math
from better_launch import BetterLaunch, launch_this

MAP_NAME = "tum_d_floor2"

# Superellipse geometry matching MPCLapController / MPCLapFollowerController (n = 4)
LAP_XC = 9.11
LAP_YC = 5.82
LAP_THETA = -0.224
LAP_RX = 7.86
LAP_RY = 7.30
LAP_N = 4

LAP_AX = 0.12405
LAP_AY = -0.02826
LAP_P = -0.96560
LAP_BX = 0.03043
LAP_BY = 0.13356
LAP_Q = -1.05455

# Traffic lights by [name, angle_deg] measured CCW from the superellipse's local +x axis
DEFAULT_TRAFFIC_LIGHTS = [
    ["light_a", -90.0],
    ["light_b", 0.0],
    ["light_c", 90.0],
    ["light_d", 180.0],
    ["light_e", 45.0],
    ["light_f", 60.0],
]


def angle_deg_to_lap_pose(angle_deg: float) -> tuple[float, float, float]:
    """Compute exact (x, y, ccw_tangent_yaw) on the superellipse at local polar angle angle_deg."""
    phi = math.radians(float(angle_deg))
    c_phi, s_phi = math.cos(phi), math.sin(phi)
    two_n = 2 * LAP_N
    r = ((c_phi / LAP_RX) ** two_n + (s_phi / LAP_RY) ** two_n) ** (-1.0 / two_n)
    u = r * c_phi
    v = r * s_phi
    ct, st = math.cos(LAP_THETA), math.sin(LAP_THETA)
    x = LAP_XC + ct * u - st * v
    y = LAP_YC + st * u + ct * v

    # Outward gradient of F(x, y) = L1^(2n) + L2^(2n); CCW tangent is (-gy, gx)
    L1 = LAP_AX * x + LAP_AY * y + LAP_P
    L2 = LAP_BX * x + LAP_BY * y + LAP_Q
    p_exp = two_n - 1
    gx = (L1 ** p_exp) * LAP_AX + (L2 ** p_exp) * LAP_BX
    gy = (L1 ** p_exp) * LAP_AY + (L2 ** p_exp) * LAP_BY
    yaw = math.atan2(gx, -gy)
    return round(x, 4), round(y, 4), round(yaw, 4)


@launch_this
def main(
    use_foxglove: bool = True,
    leader_start_angle_deg: float = -115.0,
    follower_start_offset_deg: float = 12.0,
    leader_max_velocity: float = 0.6,
    follower_max_velocity: float = 0.8,
    desired_gap_deg: float = 12.0,
    min_gap_deg: float = 6.0,
    cauchy_delta_deg: float = 4.0,
    w_gap: float = 600.0,
    traffic_lights: list = DEFAULT_TRAFFIC_LIGHTS,
):
    bl = BetterLaunch()

    # Spawn shared traffic lights along the superellipse
    resolved_lights = []
    for item in traffic_lights:
        light_name = str(item[0])
        if len(item) == 2:
            pos_x, pos_y, _ = angle_deg_to_lap_pose(item[1])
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

    if use_foxglove:
        bl.include("foxglove_bridge", "foxglove_bridge_launch.xml")

    # Compute exact on-track starting poses for leader (svea_a) and follower (svea_b)
    lead_x, lead_y, lead_yaw = angle_deg_to_lap_pose(leader_start_angle_deg)
    fol_x, fol_y, fol_yaw = angle_deg_to_lap_pose(
        leader_start_angle_deg - follower_start_offset_deg
    )

    # --- Vehicle 1: Leader (svea_a) ---
    # Runs the unmodified single-car mpc_lap_traffic node independently.
    bl.include(
        "custom_svea_core",
        "svea_tum.launch.py",
        name="svea_a",
        is_sim=True,
        is_indoor=True,
        use_map=True,
        map_name=MAP_NAME,
        initial_pose_x=lead_x,
        initial_pose_y=lead_y,
        initial_pose_a=lead_yaw,
    )

    with bl.group("svea_a"):
        bl.node(
            "custom_svea_examples",
            "mpc_lap_traffic.py",
            name="mpc_lap_traffic",
            params={
                "is_sim": True,
                "max_velocity": leader_max_velocity,
                "traffic_lights": str(resolved_lights),
                "localization/base_frame": "svea_a/base_link",
            },
        )

    # --- Vehicle 2: Follower (svea_b) ---
    # Tracks the same lap and traffic lights while keeping desired_gap_deg behind svea_a
    # using svea_a's position and velocity from /svea_a/odometry/local.
    # (use_map=False avoids spawning a second map_server.)
    bl.include(
        "custom_svea_core",
        "svea_tum.launch.py",
        name="svea_b",
        is_sim=True,
        is_indoor=True,
        use_map=False,
        map_name=MAP_NAME,
        initial_pose_x=fol_x,
        initial_pose_y=fol_y,
        initial_pose_a=fol_yaw,
    )

    with bl.group("svea_b"):
        bl.node(
            "custom_svea_examples",
            "mpc_lap_follower.py",
            name="mpc_lap_follower",
            params={
                "is_sim": True,
                "max_velocity": follower_max_velocity,
                "traffic_lights": str(resolved_lights),
                "leader_odom_topic": "/svea_a/odometry/local",
                "desired_gap_deg": desired_gap_deg,
                "min_gap_deg": min_gap_deg,
                "cauchy_delta_deg": cauchy_delta_deg,
                "w_gap": w_gap,
                "localization/base_frame": "svea_b/base_link",
            },
        )
