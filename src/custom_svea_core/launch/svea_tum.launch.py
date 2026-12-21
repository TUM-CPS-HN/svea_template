#!/usr/bin/env python3
import threading
from better_launch import BetterLaunch, launch_this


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


def _wait_for_real_car_readiness(
    bl: BetterLaunch,
    name: str,
    use_localization: bool,
    use_map: bool,
    is_indoor: bool,
    use_lidar: bool,
) -> None:
    """
    Block until Map Server, AMCL, LiDAR, calibrated IMU, local EKF, and dynamic
    map -> <name>/odom TF are all confirmed live (respecting enabled flags).
    Raises RuntimeError (triggering clean BetterLaunch shutdown) if any check fails.
    """
    bl.logger.info(
        f"[Readiness] Verifying real-hardware localization & sensor stack for '{name}'..."
    )

    best_effort_qos = bl.qos_profile(
        history="keep_last", queue_size=1, reliability="best_effort", durability="volatile"
    )
    reliable_volatile_qos = bl.qos_profile(
        history="keep_last", queue_size=10, reliability="reliable", durability="volatile"
    )
    latched_qos = bl.qos_profile(
        history="keep_last", queue_size=1, reliability="reliable", durability="transient_local"
    )

    # 1. Confirm lifecycle nodes reached ACTIVE (not stuck at CREATING / UNCONFIGURED)
    if use_localization and use_map:
        if not _ensure_lifecycle_active(bl, "/map_server", timeout=20.0):
            raise RuntimeError("map_server failed to reach ACTIVE lifecycle stage")
    if use_localization and is_indoor:
        if not _ensure_lifecycle_active(bl, f"/{name}/amcl", timeout=20.0):
            raise RuntimeError(f"/{name}/amcl failed to reach ACTIVE lifecycle stage")

    # 2. Confirm Hokuyo LiDAR is streaming scans (needed by both AMCL and safety E-stop)
    if use_localization and is_indoor and use_lidar:
        scan_topic = f"/{name}/scan"
        bl.logger.info(f"[Readiness] Waiting for LiDAR scan on {scan_topic}...")
        if _wait_for_message(
            bl, scan_topic, "sensor_msgs/msg/LaserScan", best_effort_qos, timeout=20.0
        ) is None:
            raise RuntimeError(f"Timed out waiting for LiDAR scans on {scan_topic}")

    # 3. Confirm MAVROS is up and imu_bias_remover finished its 100-sample bias calibration
    imu_topic = f"/{name}/mavros/imu/data_raw/filtered"
    bl.logger.info(f"[Readiness] Waiting for bias-calibrated IMU on {imu_topic}...")
    if _wait_for_message(
        bl, imu_topic, "sensor_msgs/msg/Imu", best_effort_qos, timeout=25.0
    ) is None:
        raise RuntimeError(f"Timed out waiting for calibrated IMU on {imu_topic}")

    # 4. Confirm local EKF is fusing IMU + wheel twist and publishing odometry
    if use_localization:
        odom_topic = f"/{name}/odometry/local"
        bl.logger.info(f"[Readiness] Waiting for local EKF odometry on {odom_topic}...")
        if _wait_for_message(
            bl, odom_topic, "nav_msgs/msg/Odometry", reliable_volatile_qos, timeout=20.0
        ) is None:
            raise RuntimeError(f"Timed out waiting for EKF odometry on {odom_topic}")

    # 5 & 6. Confirm AMCL published its initial pose and live dynamic map -> <name>/odom TF
    if use_localization and is_indoor:
        amcl_pose_topic = f"/{name}/amcl_pose"
        bl.logger.info(f"[Readiness] Waiting for AMCL pose on {amcl_pose_topic}...")
        amcl_msg = _wait_for_message(
            bl, amcl_pose_topic, "geometry_msgs/msg/PoseWithCovarianceStamped", latched_qos, timeout=20.0
        )
        if amcl_msg is None:
            raise RuntimeError(f"Timed out waiting for {amcl_pose_topic} from AMCL")

        odom_frame = f"{name}/odom"
        bl.logger.info(f"[Readiness] Waiting for live AMCL transform (map -> {odom_frame}) on /tf...")
        tf_ok = _wait_for_message(
            bl,
            "/tf",
            "tf2_msgs/msg/TFMessage",
            reliable_volatile_qos,
            timeout=20.0,
            predicate=lambda msg: any(
                t.header.frame_id.lstrip("/") == "map"
                and t.child_frame_id.lstrip("/") == odom_frame
                for t in msg.transforms
            ),
        )
        if tf_ok is None:
            raise RuntimeError(f"Timed out waiting for dynamic map -> {odom_frame} transform from AMCL on /tf")

        px = amcl_msg.pose.pose.position.x
        py = amcl_msg.pose.pose.position.y
        bl.logger.info(
            f"[Readiness] All localization & sensor checks PASSED for '{name}'! AMCL pose=({px:.2f}, {py:.2f})."
        )
    else:
        bl.logger.info(f"[Readiness] All enabled hardware checks PASSED for '{name}'.")

@launch_this
def main(
    name: str = 'self',
    is_sim: bool = True,
    is_indoor: bool = True,
    initial_pose_x: float = 0.0,
    initial_pose_y: float = 0.0,
    initial_pose_a: float = 0.0, # Yaw Angle
    ## Localization Settings
    use_localization: bool = True,
    ## Map
    use_map: bool = True,
    map_pkg: str = 'custom_svea_core',
    map_name: str = 'sml',
    ## Low-Level Interface Settings
    lli_serial_device: str = '/dev/serial/by-id/usb-SVEA_PX4_AUTOPILOT_0-if00',
    lli_baud_rate: int = 921600,
    ## LiDAR Settings
    use_lidar: bool = True,
    # Encoder Settings
    use_two_encoders: bool = False,
    ## RTK-GPS Settings
    use_rtk: bool = True,
    rtk_device: str = '/dev/ttyACM1',
    rtk_baud: int = 115200,
    rtk_username: str = '',
    rtk_password: str = '',
    ## External Communication
    use_zenoh: bool = False,
    ## Foxglove
    use_foxglove: bool = False,
    use_urdf: bool = False,
    ## Hardware Startup Readiness Gate
    wait_for_ready: bool = True,
):
    bl = BetterLaunch()

    # Start Foxglove Bridge early so you can monitor /map, /<name>/scan, and
    # /<name>/particle_cloud live while localization and readiness checks run.
    if use_foxglove:
        bl.include("foxglove_bridge", "foxglove_bridge_launch.xml",
                   port=8765)

    if use_localization:

        bl.include("svea_localization", "localization_tum.launch.py",
                   name=name,
                   is_sim=is_sim,
                   is_indoor=is_indoor,
                   initial_pose_x=initial_pose_x,
                   initial_pose_y=initial_pose_y,
                   initial_pose_a=initial_pose_a,
                   use_map=use_map,
                   map_pkg=map_pkg,
                   map_name=map_name,
                   use_lidar=use_lidar,
                   use_two_encoders=use_two_encoders,
                   use_rtk=use_rtk,
                   rtk_device=rtk_device,
                   rtk_baud=rtk_baud,
                   rtk_username=rtk_username,
                   rtk_password=rtk_password)

    if is_sim:

        bl.include("custom_svea_core", "simulation.launch.py",
                   name=name,
                   map_pkg=map_pkg,
                   map_name=map_name,
                   initial_pose_x=initial_pose_x,
                   initial_pose_y=initial_pose_y,
                   initial_pose_a=initial_pose_a)
    
    else:

        ## Start Low-Level Interface (LLI)
        # with bl.group(name):
        bl.include("custom_svea_core", "lli.xml",
                    name=name,
                    serial_device=lli_serial_device,
                    baud_rate=lli_baud_rate)
            

        # bl.node("custom_svea_core", "lidar_timer.py",
        #         name="lidar_timer",
        #         params=dict(target_frame=f"{name}/base_link",
        #                     source_frame=f"{name}/odom",
        #                     from_topic=f"{name}/scan",
        #                     to_topic=f"{name}/scan/filtered"))

        bl.node("custom_svea_core", "imu_bias_remover.py",
                name="imu_bias_remover",
                params=dict(
                    frame_id=f"{name}/imu",
                    imu_topic=f"/{name}/mavros/imu/data_raw",
                    imu_repub_topic=f"/{name}/mavros/imu/data_raw/filtered",
                ))

        if wait_for_ready:
            _wait_for_real_car_readiness(
                bl,
                name=name,
                use_localization=use_localization,
                use_map=use_map,
                is_indoor=is_indoor,
                use_lidar=use_lidar,
            )

    if use_zenoh:

        ZENOH_CONFIG = bl.find("custom_svea_core", "params/zenoh.json5")

        bl.process(f"zenoh-bridge-ros2dds -c {ZENOH_CONFIG}",
                   name="zenoh_bridge")

    if use_urdf:
        bl.include("custom_svea_core", "visualization.launch.py",
                   name=name)

