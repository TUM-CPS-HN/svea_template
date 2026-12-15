#!/usr/bin/env python3

import math
import casadi as ca
import numpy as np
from rclpy.node import Node


class MPCLapController:
    """
    MPC controller for tracking a rotated superellipse lap on tum_d_floor2
    while obeying multiple timed traffic lights using forbidden angular sectors.

    State vector:   x = [x, y, theta, v, steering]  (rear-axle position)
    Control vector: u = [acceleration, steering_rate]
    """

    def __init__(self, node: Node = None, max_lights: int = 8, max_velocity: float = 1.0) -> None:
        self._node = node
        self.max_lights = max_lights

        # Horizon and discretization step [s]
        self.N = 25
        self.dt_val = 0.25
        self.dt = ca.DM(self.dt_val)

        # Rotated superellipse parameters: (ax*x + ay*y + p)^(2n) + (bx*x + by*y + q)^(2n) = c^(2n)
        self.ax = 0.12405
        self.ay = -0.02826
        self.p = -0.96560
        self.bx = 0.03043
        self.by = 0.13356
        self.q = -1.05455
        self.c_val = 1.0
        self.n = 4

        # Center of the superellipse (intersection of L1 = 0 and L2 = 0)
        self.xc = 9.11
        self.yc = 5.82

        # Objective weights
        self.w_dist = 3000.0
        self.w_dist_final = 0.5 * self.N * self.w_dist
        # Weighted high enough relative to w_dist so parking facing backwards on the
        # curve is heavily penalized compared to merging cleanly in the CCW direction.
        self.w_heading_final = 100.0
        self.w_progress = 25.0
        self.w_accel = 1.5
        self.w_steer_rate = 5.0
        self.w_slack_light = 2500.0

        # Physical vehicle bounds (matching mpc_park.py / SVEA)
        self.min_steering = np.radians(-40.0)
        self.max_steering = np.radians(40.0)

        self.min_steering_rate = np.radians(-35.0)
        self.max_steering_rate = np.radians(35.0)

        self.min_velocity = 0.0
        self.max_velocity = float(max_velocity)

        self.min_acceleration = -0.8
        self.max_acceleration = 0.8

        # Wheelbase (matches Bicycle4D.L = 0.32 m) and base_link -> rear_axle offset [m]
        self.L = ca.DM(0.32)
        self.rear_axle_offset = 0.15

        # Symmetric angular exclusion threshold around each traffic light [rad]
        self.light_angle_threshold = np.radians(3.0)

        # Setup CasADi Opti problem once
        self.opti = ca.Opti()

        self.define_state_and_control_variables()
        self.set_objective_function()
        self.set_state_constraints()
        self.set_control_input_constraints()
        self.set_solver_options()

        self.sol = None
        self._prev_x = None
        self._prev_u = None
        self._consecutive_failures = 0

        # Run a silent dummy solve at construction time to trigger one-time CasADi/IPOPT/MUMPS
        # initialization (~300-500 ms) before driving begins, preventing Tick 1 from timing out
        # against ipopt.max_wall_time.
        self._warmup_solver()

    def _warmup_solver(self):
        dummy_state = np.array([7.49, -1.30, -0.224, 0.0, 0.0])
        zone_units = np.zeros((2, self.max_lights))
        zone_units[0, :] = 1.0
        self.opti.set_value(self.x_init, dummy_state)
        self.opti.set_value(self.light_zone_unit, zone_units)
        self.opti.set_value(self.light_cos_thresh, np.ones(self.max_lights))
        self.opti.set_value(self.light_active, np.zeros((self.max_lights, self.N)))
        self.opti.set_initial(self.x, np.tile(dummy_state[:, None], (1, self.N + 1)))
        self.opti.set_initial(self.u, np.zeros((2, self.N)))
        self.opti.set_initial(self.s_light, 0.0)
        try:
            self.opti.solve()
        except RuntimeError:
            pass

    def _n_distance(self, x_pos, y_pos):
        """Normalized 2n-th root superellipse radius (equals 1.0 on the lap curve)."""
        L1 = self.ax * x_pos + self.ay * y_pos + self.p
        L2 = self.bx * x_pos + self.by * y_pos + self.q
        F = L1 ** (2 * self.n) + L2 ** (2 * self.n)
        return (F + 1e-8) ** (1.0 / (2 * self.n))

    def compute_control(self, state, traffic_lights=None):
        """
        Compute steering angle and velocity commands using MPC.

        :param state: Current vehicle state [x, y, theta, v, delta] (at base_link)
        :param traffic_lights: Optional list of dicts or tuples describing traffic lights:
            Each item can be:
              - dict: {'pos': (lx, ly), 'windows': [(ys_rel, re_rel), ...]}
              - tuple: (lx, ly, [(ys_rel, re_rel), ...])
            where ys_rel = Y_s - curr [s] and re_rel = R_e - curr [s].
        :return: (steering_cmd, velocity_cmd)
        """
        state = self.bound_initial_state(state)

        # Transform base_link position to rear_axle
        yaw = state[2]
        state[0] = state[0] - self.rear_axle_offset * np.cos(yaw)
        state[1] = state[1] - self.rear_axle_offset * np.sin(yaw)

        # Unwrap yaw to stay continuous with the previous warm-start trajectory so a +-pi
        # wrap from LocalizationInterface never injects a 2*pi jump into x_guess and causes
        # IPOPT to spin the car in a 360-deg circle to bridge the discontinuity.
        if self._prev_x is not None:
            ref_yaw = float(self._prev_x[2, 1])
            state[2] = ref_yaw + math.atan2(
                math.sin(state[2] - ref_yaw), math.cos(state[2] - ref_yaw)
            )

        zone_units, cos_thresh, active_mask = self._build_traffic_light_params(
            traffic_lights or []
        )

        self.opti.set_value(self.x_init, state)
        self.opti.set_value(self.light_zone_unit, zone_units)
        self.opti.set_value(self.light_cos_thresh, cos_thresh)
        self.opti.set_value(self.light_active, active_mask)

        # Warm-start solver from previous optimal trajectory
        if self._prev_x is not None and self._prev_u is not None:
            x_guess = np.hstack([self._prev_x[:, 1:], self._prev_x[:, -1:]])
            x_guess[:, 0] = state
            u_guess = np.hstack([self._prev_u[:, 1:], self._prev_u[:, -1:]])
            self.opti.set_initial(self.x, x_guess)
            self.opti.set_initial(self.u, u_guess)
        else:
            x_guess = np.tile(np.asarray(state, dtype=float)[:, None], (1, self.N + 1))
            self.opti.set_initial(self.x, x_guess)
            self.opti.set_initial(self.u, np.zeros((2, self.N)))

        # Initialize s_light to be immediately feasible for x_guess so IPOPT
        # does not waste iterations restoring primal feasibility on active lights
        rx_g = x_guess[0, 1:] - self.xc
        ry_g = x_guess[1, 1:] - self.yc
        r_g = np.sqrt(rx_g ** 2 + ry_g ** 2 + 1e-8)
        ux_g = rx_g / r_g
        uy_g = ry_g / r_g
        cos_sim_g = (
            zone_units[0:1, :].T * ux_g[None, :]
            + zone_units[1:2, :].T * uy_g[None, :]
        )
        denom_g = (1.0 - cos_thresh)[:, None] + 1e-6
        viol_g = active_mask * (cos_sim_g - cos_thresh[:, None]) / denom_g
        self.opti.set_initial(self.s_light, np.maximum(0.0, viol_g))

        try:
            self.sol = self.opti.solve()
            self._prev_x = np.array(self.sol.value(self.x))
            self._prev_u = np.array(self.sol.value(self.u))
            self._consecutive_failures = 0

            steering_cmd = float(self._prev_x[4, 1])
            velocity_cmd = float(self._prev_x[3, 1])
            return steering_cmd, velocity_cmd

        except RuntimeError as e:
            status = ""
            try:
                status = self.opti.stats().get("return_status", "")
            except Exception:
                pass

            if (
                status in ("Maximum_WallTime_Exceeded", "Maximum_Iterations_Exceeded")
                and self._consecutive_failures < 5
            ):
                self._consecutive_failures += 1

                # Never overwrite _prev_x with an unconverged opti.debug.value() iterate:
                # partial iterates can point into the wrong local optimum (e.g., turning
                # the wrong way onto the curve) and poison subsequent warm-starts.
                # Instead, shift the last valid converged trajectory if we have one, or
                # stay stopped with a clean cold-start if no valid plan exists yet.
                if self._prev_x is not None and self._prev_x.shape[1] > 2:
                    shifted_x = np.hstack([self._prev_x[:, 1:], self._prev_x[:, -1:]])
                    shifted_u = np.hstack([self._prev_u[:, 1:], self._prev_u[:, -1:]])
                    self._prev_x = shifted_x
                    self._prev_u = shifted_u
                    steering_cmd = float(np.clip(shifted_x[4, 1], self.min_steering, self.max_steering))
                    velocity_cmd = float(np.clip(shifted_x[3, 1], self.min_velocity, self.max_velocity))
                else:
                    steering_cmd, velocity_cmd = 0.0, 0.0

                if self._node is not None:
                    self._node.get_logger().warn(
                        f"IPOPT hit {status} ({self._consecutive_failures}/5); "
                        f"using fallback cmd (steer={np.degrees(steering_cmd):.1f} deg, v={velocity_cmd:.2f} m/s)"
                    )
                return steering_cmd, velocity_cmd

            if self._node is not None:
                self._node.get_logger().error(f"IPOPT Failed ({status}): {e}")
            self._prev_x = None
            self._prev_u = None
            self._consecutive_failures = 0
            return 0.0, 0.0

    def _build_traffic_light_params(self, traffic_lights):
        """Convert traffic light positions and (Y_s - curr, R_e - curr) windows into CasADi parameters."""
        zone_units = np.zeros((2, self.max_lights))
        zone_units[0, :] = 1.0
        cos_thresh = np.ones(self.max_lights)
        active_mask = np.zeros((self.max_lights, self.N))
        light_cos = math.cos(self.light_angle_threshold)

        for m in range(min(len(traffic_lights), self.max_lights)):
            item = traffic_lights[m]
            if isinstance(item, dict):
                lx, ly = item["pos"]
                windows = item.get("windows", [])
            else:
                lx, ly, windows = item

            lrx = lx - self.xc
            lry = ly - self.yc
            R_m = max(1.0, math.hypot(lrx, lry))

            zone_units[0, m] = lrx / R_m
            zone_units[1, m] = lry / R_m
            cos_thresh[m] = light_cos

            for ys_rel, re_rel in windows:
                # s = floor((Y_s - curr) / dt), e = ceil((R_e - curr) / dt)
                s_step = math.floor(ys_rel / self.dt_val)
                e_step = math.ceil(re_rel / self.dt_val)

                k_start = max(1, s_step)
                k_end = min(self.N, e_step)
                if k_start <= k_end:
                    # k_idx in 0..N-1 corresponds to predicted state x[:, k_idx + 1]
                    active_mask[m, (k_start - 1):k_end] = 1.0

        return zone_units, cos_thresh, active_mask

    def get_optimal_control(self, all=True):
        if self.sol is not None:
            u_opt = np.array(self.sol.value(self.u))
            return u_opt if all else u_opt[:, 0]
        return None

    def get_optimal_states(self):
        if self.sol is not None:
            return np.array(self.sol.value(self.x))
        return None

    def define_state_and_control_variables(self):
        self.x = self.opti.variable(5, self.N + 1)  # [x, y, theta, v, steering]
        self.u = self.opti.variable(2, self.N)      # [acceleration, steering_rate]

        # Non-negative slack keeps traffic-light constraints feasible under edge cases
        self.s_light = self.opti.variable(self.max_lights, self.N)

        self.x_init = self.opti.parameter(5)
        self.light_zone_unit = self.opti.parameter(2, self.max_lights)
        self.light_cos_thresh = self.opti.parameter(self.max_lights)
        self.light_active = self.opti.parameter(self.max_lights, self.N)

    def set_objective_function(self):
        self.objective = 0.0

        # 1. Superellipse n-distance error + 4. Energy / smoothness cost
        for k in range(self.N):
            xk = self.x[0, k + 1]
            yk = self.x[1, k + 1]
            dn = self._n_distance(xk, yk)

            w_d = self.w_dist_final if (k == self.N - 1) else self.w_dist
            self.objective += w_d * (dn - self.c_val) ** 2

            self.objective += (
                self.w_accel * self.u[0, k] ** 2
                + self.w_steer_rate * self.u[1, k] ** 2
            )

            for m in range(self.max_lights):
                self.objective += self.w_slack_light * (
                    self.s_light[m, k] ** 2 + 0.2 * self.s_light[m, k]
                )

        # 2. Terminal heading error at step N: 1 - u . v
        xN = self.x[0, self.N]
        yN = self.x[1, self.N]
        thN = self.x[2, self.N]

        L1_N = self.ax * xN + self.ay * yN + self.p
        L2_N = self.bx * xN + self.by * yN + self.q
        p_exp = 2 * self.n - 1
        gx = (L1_N ** p_exp) * self.ax + (L2_N ** p_exp) * self.bx
        gy = (L1_N ** p_exp) * self.ay + (L2_N ** p_exp) * self.by
        g_norm = ca.sqrt(gx ** 2 + gy ** 2 + 1e-8)

        # Unit CCW tangent vector (normal to gradient) and car heading unit vector
        ux = -gy / g_norm
        uy = gx / g_norm
        vx = ca.cos(thN)
        vy = ca.sin(thN)
        self.objective += self.w_heading_final * (1.0 - (ux * vx + uy * vy))

        # 3. Angle progress between initial (0) and final (N) state
        rx_0 = self.x[0, 0] - self.xc
        ry_0 = self.x[1, 0] - self.yc
        rx_N = xN - self.xc
        ry_N = yN - self.yc
        norm_0 = ca.sqrt(rx_0 ** 2 + ry_0 ** 2 + 1e-8)
        norm_N = ca.sqrt(rx_N ** 2 + ry_N ** 2 + 1e-8)
        sin_dphi = (rx_0 * ry_N - ry_0 * rx_N) / (norm_0 * norm_N)
        self.objective -= self.w_progress * sin_dphi

        self.opti.minimize(self.objective)

    def set_state_constraints(self):
        self.opti.subject_to(self.x[:, 0] == self.x_init)

        for k in range(self.N):
            # Kinematic bicycle model
            x_next = self.x[0, k] + self.dt * self.x[3, k] * ca.cos(self.x[2, k])
            y_next = self.x[1, k] + self.dt * self.x[3, k] * ca.sin(self.x[2, k])
            theta_next = self.x[2, k] + self.dt * (self.x[3, k] / self.L) * ca.tan(self.x[4, k])
            v_next = self.x[3, k] + self.dt * self.u[0, k]
            delta_next = self.x[4, k] + self.dt * self.u[1, k]

            self.opti.subject_to(self.x[0, k + 1] == x_next)
            self.opti.subject_to(self.x[1, k + 1] == y_next)
            self.opti.subject_to(self.x[2, k + 1] == theta_next)
            self.opti.subject_to(self.x[3, k + 1] == v_next)
            self.opti.subject_to(self.x[4, k + 1] == delta_next)

            # Velocity and steering angle bounds
            self.opti.subject_to(self.x[3, k + 1] <= self.max_velocity)
            self.opti.subject_to(self.x[3, k + 1] >= self.min_velocity)

            self.opti.subject_to(self.x[4, k + 1] <= self.max_steering)
            self.opti.subject_to(self.x[4, k + 1] >= self.min_steering)

            # Traffic light forbidden cosine-similarity constraints
            rx_k = self.x[0, k + 1] - self.xc
            ry_k = self.x[1, k + 1] - self.yc
            r_norm = ca.sqrt(rx_k ** 2 + ry_k ** 2 + 1e-8)
            ux_k = rx_k / r_norm
            uy_k = ry_k / r_norm

            for m in range(self.max_lights):
                self.opti.subject_to(self.s_light[m, k] >= 0.0)
                cos_sim = ux_k * self.light_zone_unit[0, m] + uy_k * self.light_zone_unit[1, m]
                denom = 1.0 - self.light_cos_thresh[m] + 1e-6
                norm_violation = (cos_sim - self.light_cos_thresh[m]) / denom
                self.opti.subject_to(
                    self.light_active[m, k] * norm_violation <= self.s_light[m, k]
                )

    def set_control_input_constraints(self):
        for k in range(self.N):
            self.opti.subject_to(self.min_acceleration <= self.u[0, k])
            self.opti.subject_to(self.u[0, k] <= self.max_acceleration)

            self.opti.subject_to(self.min_steering_rate <= self.u[1, k])
            self.opti.subject_to(self.u[1, k] <= self.max_steering_rate)

    def set_solver_options(self):
        opts = {
            "detect_simple_bounds": True,
            "ipopt.print_level": 0,
            "print_time": 0,
            "ipopt.max_iter": 100,
            "ipopt.max_wall_time": 0.25,
            "ipopt.tol": 1e-3,
            "ipopt.acceptable_tol": 1e-2,
        }
        self.opti.solver("ipopt", opts)

    def bound_initial_state(self, state):
        bounded_state = list(state)
        bounded_state[3] = float(np.clip(bounded_state[3], self.min_velocity, self.max_velocity))
        bounded_state[4] = float(np.clip(bounded_state[4], self.min_steering, self.max_steering))
        return bounded_state
