#! /usr/bin/env python3
import math
import threading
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


def _ensure_lifecycle_active(bl: BetterLaunch, fullname: str, timeout: float = 20.0) -> bool:
    """Verify a BetterLaunch lifecycle node is connected and transitioned to ACTIVE."""
    node = bl.query_node(fullname)
    if node is None:
        bl.logger.error(f"[Readiness] Lifecycle node '{fullname}' was not found in the launch tree.")
        return False
    if not node.is_ros2_connected(timeout=timeout):
        bl.logger.error(f"[Readiness] '{fullname}' did not register with ROS 2 within {timeout:.1f}s.")
        return False
    # On ROS 2 Jazzy / Jetson, lifecycle services can appear shortly after node discovery
    if not node.is_lifecycle_node(timeout=10.0):
        bl.logger.error(f"[Readiness] '{fullname}' did not expose lifecycle services within 10.0s.")
        return False
    if not node.lifecycle.transition("ACTIVE"):
        bl.logger.error(
            f"[Readiness] Failed to transition '{fullname}' to ACTIVE "
            f"(current stage: {node.lifecycle.current_stage})."
        )
        return False
    bl.logger.info(f"[Readiness] Lifecycle node '{fullname}' confirmed ACTIVE.")
    return True


def _wait_for_message(
    bl: BetterLaunch,
    topic: str,
    msg_type: str,
    qos_profile=10,
    timeout: float = 25.0,
    predicate=None,
):
    """Thread-safe wait for a single matching message on `topic` (safe on high-rate topics)."""
    event = threading.Event()
    holder = []

    def _cb(msg):
        if event.is_set():
            return
        if predicate is not None and not predicate(msg):
            return
        holder.append(msg)
        event.set()

    sub = bl.subscriber(topic, msg_type, _cb, qos_profile=qos_profile)
    try:
        if not event.wait(timeout=timeout):
            return None
        return holder[0]
    finally:
        bl.shared_node.destroy_subscription(sub)


def _wait_for_real_car_readiness(bl: BetterLaunch) -> None:
    """
    Block until Map Server, AMCL, LiDAR, calibrated IMU, local EKF, and dynamic
    map -> self/odom TF are all confirmed live. Raises RuntimeError (triggering
    clean BetterLaunch shutdown) if any check fails so the car never moves unlocalized.
    """
    bl.logger.info("[Readiness] Verifying real-hardware localization & sensor stack before starting MPC...")

    # 1. Confirm lifecycle nodes reached ACTIVE (not stuck at CREATING / UNCONFIGURED)
    if not _ensure_lifecycle_active(bl, "/map_server", timeout=20.0):
        raise RuntimeError("map_server failed to reach ACTIVE lifecycle stage")
    if not _ensure_lifecycle_active(bl, "/self/amcl", timeout=20.0):
        raise RuntimeError("/self/amcl failed to reach ACTIVE lifecycle stage")

    best_effort_qos = bl.qos_profile(
        history="keep_last", queue_size=1, reliability="best_effort", durability="volatile"
    )
    reliable_volatile_qos = bl.qos_profile(
        history="keep_last", queue_size=10, reliability="reliable", durability="volatile"
    )
    latched_qos = bl.qos_profile(
        history="keep_last", queue_size=1, reliability="reliable", durability="transient_local"
    )

    # 2. Confirm Hokuyo LiDAR is streaming scans (needed by both AMCL and safety E-stop)
    bl.logger.info("[Readiness] Waiting for LiDAR scan on /self/scan...")
    if _wait_for_message(bl, "/self/scan", "sensor_msgs/msg/LaserScan", best_effort_qos, timeout=20.0) is None:
        raise RuntimeError("Timed out waiting for LiDAR scans on /self/scan")

    # 3. Confirm MAVROS is up and imu_bias_remover finished its 100-sample bias calibration
    bl.logger.info("[Readiness] Waiting for bias-calibrated IMU on /self/mavros/imu/data_raw/filtered...")
    if _wait_for_message(
        bl, "/self/mavros/imu/data_raw/filtered", "sensor_msgs/msg/Imu", best_effort_qos, timeout=25.0
    ) is None:
        raise RuntimeError("Timed out waiting for calibrated IMU on /self/mavros/imu/data_raw/filtered")

    # 4. Confirm local EKF is fusing IMU + wheel twist and publishing odometry
    bl.logger.info("[Readiness] Waiting for local EKF odometry on /self/odometry/local...")
    if _wait_for_message(
        bl, "/self/odometry/local", "nav_msgs/msg/Odometry", reliable_volatile_qos, timeout=20.0
    ) is None:
        raise RuntimeError("Timed out waiting for EKF odometry on /self/odometry/local")

    # 5. Confirm AMCL published its initial pose (latched TRANSIENT_LOCAL topic)
    bl.logger.info("[Readiness] Waiting for AMCL pose on /self/amcl_pose...")
    amcl_msg = _wait_for_message(
        bl, "/self/amcl_pose", "geometry_msgs/msg/PoseWithCovarianceStamped", latched_qos, timeout=20.0
    )
    if amcl_msg is None:
        raise RuntimeError("Timed out waiting for /self/amcl_pose from AMCL")

    # 6. Confirm AMCL is actively broadcasting dynamic map -> self/odom on /tf
    #    (static_transform_publisher only publishes on /tf_static, so a map -> self/odom
    #    transform on /tf proves AMCL processed LiDAR scans and overrode the (0,0) fallback).
    bl.logger.info("[Readiness] Waiting for live AMCL transform (map -> self/odom) on /tf...")
    tf_ok = _wait_for_message(
        bl,
        "/tf",
        "tf2_msgs/msg/TFMessage",
        reliable_volatile_qos,
        timeout=20.0,
        predicate=lambda msg: any(
            t.header.frame_id.lstrip("/") == "map"
            and t.child_frame_id.lstrip("/") == "self/odom"
            for t in msg.transforms
        ),
    )
    if tf_ok is None:
        raise RuntimeError("Timed out waiting for dynamic map -> self/odom transform from AMCL on /tf")

    px = amcl_msg.pose.pose.position.x
    py = amcl_msg.pose.pose.position.y
    bl.logger.info(
        f"[Readiness] All localization & sensor checks PASSED! "
        f"AMCL pose=({px:.2f}, {py:.2f}). Spawning mpc_lap_traffic..."
    )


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

    # Start Foxglove Bridge early so you can watch /map, /self/scan, and
    # /self/particle_cloud live while the readiness gate runs.
    if use_foxglove:
        bl.include("foxglove_bridge", "foxglove_bridge_launch.xml")

    if not is_sim:
        # Start SVEA hardware + localization stack
        bl.include(
            "custom_svea_core",
            "svea_tum.launch.py",
            is_sim=is_sim,
            map_name=MAP_NAME,
            initial_pose_x=initial_pose_x,
            initial_pose_y=initial_pose_y,
            initial_pose_a=initial_pose_a,
        )

        # Block here until AMCL, LiDAR, IMU bias calibration, and EKF are all live.
        # Raises RuntimeError and shuts down cleanly if anything fails to come up.
        _wait_for_real_car_readiness(bl)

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

        for name, (init_x, init_y, init_a) in INITIAL_POSES.items():
            bl.include(
                "custom_svea_core",
                "svea_tum.launch.py",
                name=name,
                is_sim=is_sim,
                is_indoor=True,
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
