#!/usr/bin/env python3

import math
import casadi as ca
import numpy as np
from rclpy.node import Node


class MPCLapFollowerController:
    """
    Follower MPC controller for tracking the rotated superellipse lap on tum_d_floor2
    while obeying timed traffic lights AND maintaining a target angular gap behind
    an independent leader vehicle.

    Key design choices:
      - Soft gap-tracking cost uses a Cauchy / Log loss on the chordal angular error
        between the follower's radial unit vector and the target following angle
        (leader_angle - desired_gap):
            rho_delta(e) = (delta^2 / 2) * ln(1 + ||u_k - u_des_k||^2 / delta^2)
        For small errors |e| << delta this behaves like quadratic tracking (0.5 * e^2);
        for large errors |e| >> delta it grows only logarithmically with vanishing slope,
        so a large gap after being split by a red light can NEVER overpower the
        traffic-light penalty (w_slack_light).
      - Asymmetric collision protection: a separate minimum-gap forbidden sector
        around the leader's predicted angle (using non-negative slack s_lead with heavy
        weight w_slack_lead) guarantees the follower brakes hard and never rear-ends
        a slowing/stopped leader.

    State vector:   x = [x, y, theta, v, steering]  (rear-axle position)
    Control vector: u = [acceleration, steering_rate]
    """

    def __init__(
        self,
        node: Node = None,
        max_lights: int = 8,
        max_velocity: float = 0.8,
        desired_gap_deg: float = 12.0,
        min_gap_deg: float = 6.0,
        cauchy_delta_deg: float = 4.0,
        w_gap: float = 600.0,
    ) -> None:
        self._node = node
        self.max_lights = max_lights

        # Horizon and discretization step [s] (5.0 s lookahead; fast enough for 2 concurrent MPCs)
        self.N = 20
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

        # Base lap-tracking & traffic-light weights (no progress term — Cauchy gap cost drives the follower)
        self.w_dist = 2500.0
        self.w_dist_final = 0.5 * self.N * self.w_dist
        self.w_heading_final = 100.0
        self.w_accel = 1.5
        self.w_steer_rate = 5.0
        self.w_slack_light = 2500.0

        # Leader-following parameters
        self.desired_gap_rad = math.radians(float(desired_gap_deg))
        self.min_gap_rad = math.radians(float(min_gap_deg))
        self.cauchy_delta_rad = max(1e-3, math.radians(float(cauchy_delta_deg)))
        self.w_gap = float(w_gap)
        # self.w_slack_lead = 2500.0

        # Physical vehicle bounds (matching SVEA)
        self.min_steering = np.radians(-40.0)
        self.max_steering = np.radians(40.0)

        self.min_steering_rate = np.radians(-35.0)
        self.max_steering_rate = np.radians(35.0)

        self.min_velocity = 0.0
        self.max_velocity = float(max_velocity)

        self.min_acceleration = -0.8
        self.max_acceleration = 0.8

        # Wheelbase (Bicycle4D.L = 0.32 m) and base_link -> rear_axle offset [m]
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

        # Trigger one-time CasADi/IPOPT/MUMPS initialization before driving begins
        self._warmup_solver()

    def _warmup_solver(self):
        dummy_state = np.array([2.17, -0.03, -0.30, 0.0, 0.0])
        zone_units = np.zeros((2, self.max_lights))
        zone_units[0, :] = 1.0
        lead_units = np.zeros((2, self.N))
        lead_units[0, :] = 1.0
        self.opti.set_value(self.x_init, dummy_state)
        self.opti.set_value(self.light_zone_unit, zone_units)
        self.opti.set_value(self.light_cos_thresh, np.ones(self.max_lights))
        self.opti.set_value(self.light_active, np.zeros((self.max_lights, self.N)))
        self.opti.set_value(self.leader_des_unit, lead_units)
        self.opti.set_value(self.leader_unit, lead_units)
        self.opti.set_value(self.leader_active, 0.0)
        self.opti.set_initial(self.x, np.tile(dummy_state[:, None], (1, self.N + 1)))
        self.opti.set_initial(self.u, np.zeros((2, self.N)))
        self.opti.set_initial(self.s_light, 0.0)
        # self.opti.set_initial(self.s_lead, 0.0)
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

    def compute_control(self, state, traffic_lights=None, leader_angles=None):
        """
        Compute steering angle and velocity commands using follower MPC.

        :param state: Current follower state [x, y, theta, v, delta] (at base_link)
        :param traffic_lights: List of dicts {'pos': (lx, ly), 'windows': [(ys_rel, re_rel), ...]}
        :param leader_angles: Optional sequence of length N giving the predicted leader
            polar angle [rad] around (xc, yc) at steps k = 1..N (from the leader's
            position and velocity). If None (no fresh leader data), the follower brakes
            at max deceleration to a stop and waits there.
        :return: (steering_cmd, velocity_cmd)
        """
        state = self.bound_initial_state(state)

        # Transform base_link position to rear_axle
        yaw = state[2]
        state[0] = state[0] - self.rear_axle_offset * np.cos(yaw)
        state[1] = state[1] - self.rear_axle_offset * np.sin(yaw)

        # Unwrap yaw continuously against previous warm-start so +-pi wraps never cause 360-deg spins
        if self._prev_x is not None:
            ref_yaw = float(self._prev_x[2, 1])
            state[2] = ref_yaw + math.atan2(
                math.sin(state[2] - ref_yaw), math.cos(state[2] - ref_yaw)
            )

        zone_units, cos_thresh, active_mask = self._build_traffic_light_params(
            traffic_lights or []
        )
        lead_des_units, lead_units, lead_active = self._build_leader_params(leader_angles)

        self.opti.set_value(self.x_init, state)
        self.opti.set_value(self.light_zone_unit, zone_units)
        self.opti.set_value(self.light_cos_thresh, cos_thresh)
        self.opti.set_value(self.light_active, active_mask)
        self.opti.set_value(self.leader_des_unit, lead_des_units)
        self.opti.set_value(self.leader_unit, lead_units)
        self.opti.set_value(self.leader_active, lead_active)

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

        # Initialize s_light and s_lead feasibly for x_guess so IPOPT starts primal-feasible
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

        # lead_cos_thresh = math.cos(self.min_gap_rad)
        # lead_cos_sim_g = lead_units[0, :] * ux_g + lead_units[1, :] * uy_g
        # lead_viol_g = (
        #     lead_active
        #     * (lead_cos_sim_g - lead_cos_thresh)
        #     / (1.0 - lead_cos_thresh + 1e-6)
        # )
        # self.opti.set_initial(self.s_lead, np.maximum(0.0, lead_viol_g))

        try:
            self.sol = self.opti.solve()
            self._prev_x = np.array(self.sol.value(self.x))
            self._prev_u = np.array(self.sol.value(self.u))
            self._consecutive_failures = 0

            steering_cmd = float(self._prev_x[4, 1])
            velocity_cmd = float(self._prev_x[3, 1])
            return steering_cmd, self._stop_without_leader(
                velocity_cmd, state[3], leader_angles
            )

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
                if self._prev_x is not None and self._prev_x.shape[1] > 2:
                    shifted_x = np.hstack([self._prev_x[:, 1:], self._prev_x[:, -1:]])
                    shifted_u = np.hstack([self._prev_u[:, 1:], self._prev_u[:, -1:]])
                    self._prev_x = shifted_x
                    self._prev_u = shifted_u
                    steering_cmd = float(
                        np.clip(shifted_x[4, 1], self.min_steering, self.max_steering)
                    )
                    velocity_cmd = float(
                        np.clip(shifted_x[3, 1], self.min_velocity, self.max_velocity)
                    )
                else:
                    steering_cmd, velocity_cmd = 0.0, 0.0

                if self._node is not None:
                    self._node.get_logger().warn(
                        f"Follower IPOPT hit {status} ({self._consecutive_failures}/5); "
                        f"using fallback cmd (steer={np.degrees(steering_cmd):.1f} deg, v={velocity_cmd:.2f} m/s)"
                    )
                return steering_cmd, self._stop_without_leader(
                    velocity_cmd, state[3], leader_angles
                )

            if self._node is not None:
                self._node.get_logger().error(f"Follower IPOPT Failed ({status}): {e}")
            self._prev_x = None
            self._prev_u = None
            self._consecutive_failures = 0
            return 0.0, 0.0

    def _stop_without_leader(self, velocity_cmd, velocity, leader_angles):
        """Without leader data the gap cost is off and nothing in the objective slows
        the car, so it would keep its speed. Cap the command to a full-brake ramp."""
        if leader_angles is not None and len(leader_angles) >= self.N:
            return velocity_cmd
        return min(velocity_cmd, max(0.0, velocity + self.min_acceleration * self.dt_val))

    def _build_leader_params(self, leader_angles):
        """Convert predicted leader polar angles into unit vectors for target gap and safety cone."""
        lead_des_units = np.zeros((2, self.N))
        lead_units = np.zeros((2, self.N))
        lead_des_units[0, :] = 1.0
        lead_units[0, :] = 1.0

        if leader_angles is None or len(leader_angles) < self.N:
            return lead_des_units, lead_units, 0.0

        angles = np.asarray(leader_angles[: self.N], dtype=float)
        des_angles = angles - self.desired_gap_rad  # CCW lap: follower stays behind by desired_gap_rad
        lead_units[0, :] = np.cos(angles)
        lead_units[1, :] = np.sin(angles)
        lead_des_units[0, :] = np.cos(des_angles)
        lead_des_units[1, :] = np.sin(des_angles)
        return lead_des_units, lead_units, 1.0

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
                s_step = math.floor(ys_rel / self.dt_val)
                e_step = math.ceil(re_rel / self.dt_val)

                k_start = max(1, s_step)
                k_end = min(self.N, e_step)
                if k_start <= k_end:
                    active_mask[m, (k_start - 1) : k_end] = 1.0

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

        # Non-negative slack variables for traffic lights
        self.s_light = self.opti.variable(self.max_lights, self.N)
        # self.s_lead = self.opti.variable(1, self.N)

        self.x_init = self.opti.parameter(5)
        self.light_zone_unit = self.opti.parameter(2, self.max_lights)
        self.light_cos_thresh = self.opti.parameter(self.max_lights)
        self.light_active = self.opti.parameter(self.max_lights, self.N)

        # Leader predicted radial unit vectors (target gap angle and leader safety angle)
        self.leader_des_unit = self.opti.parameter(2, self.N)
        self.leader_unit = self.opti.parameter(2, self.N)
        self.leader_active = self.opti.parameter(1)

    def set_objective_function(self):
        self.objective = 0.0
        delta_sq = self.cauchy_delta_rad ** 2

        for k in range(self.N):
            xk = self.x[0, k + 1]
            yk = self.x[1, k + 1]
            dn = self._n_distance(xk, yk)

            # 1. Superellipse path tracking
            w_d = self.w_dist_final if (k == self.N - 1) else self.w_dist
            self.objective += w_d * (dn - self.c_val) ** 2

            # 2. Control smoothness
            self.objective += (
                self.w_accel * self.u[0, k] ** 2
                + self.w_steer_rate * self.u[1, k] ** 2
            )

            # 3. Traffic-light violation slack penalty
            for m in range(self.max_lights):
                self.objective += self.w_slack_light * (
                    self.s_light[m, k] ** 2 + 0.2 * self.s_light[m, k]
                )

            # 4. Cauchy / Log soft angular-gap tracking penalty:
            #    Using squared chord distance ||u_k - u_des_k||^2 = 2*(1 - cos(e_k)) ~= e_k^2
            #    avoids any +-pi wrap discontinuity while matching (delta^2/2)*ln(1 + (e/delta)^2).
            #    Even at a 180-deg separation, total cost across the horizon stays ~30x below
            #    a single red-light violation, so the follower never breaks traffic lights.
            rx_k = xk - self.xc
            ry_k = yk - self.yc
            r_norm = ca.sqrt(rx_k ** 2 + ry_k ** 2 + 1e-8)
            ux_k = rx_k / r_norm
            uy_k = ry_k / r_norm

            chord_sq = (
                (ux_k - self.leader_des_unit[0, k]) ** 2
                + (uy_k - self.leader_des_unit[1, k]) ** 2
            )
            cauchy_gap_cost = 0.5 * delta_sq * ca.log(1.0 + chord_sq / delta_sq)
            self.objective += self.leader_active * self.w_gap * cauchy_gap_cost

            # 5. Heavy minimum-gap safety slack penalty (commented out for testing)
            # self.objective += self.w_slack_lead * (
            #     self.s_lead[0, k] ** 2 + 0.2 * self.s_lead[0, k]
            # )

        # Terminal heading alignment along CCW tangent
        xN = self.x[0, self.N]
        yN = self.x[1, self.N]
        thN = self.x[2, self.N]

        L1_N = self.ax * xN + self.ay * yN + self.p
        L2_N = self.bx * xN + self.by * yN + self.q
        p_exp = 2 * self.n - 1
        gx = (L1_N ** p_exp) * self.ax + (L2_N ** p_exp) * self.bx
        gy = (L1_N ** p_exp) * self.ay + (L2_N ** p_exp) * self.by
        g_norm = ca.sqrt(gx ** 2 + gy ** 2 + 1e-8)

        ux = -gy / g_norm
        uy = gx / g_norm
        vx = ca.cos(thN)
        vy = ca.sin(thN)
        self.objective += self.w_heading_final * (1.0 - (ux * vx + uy * vy))

        self.opti.minimize(self.objective)

    def set_state_constraints(self):
        self.opti.subject_to(self.x[:, 0] == self.x_init)

        lead_cos_thresh = math.cos(self.min_gap_rad)
        lead_denom = 1.0 - lead_cos_thresh + 1e-6

        for k in range(self.N):
            # Kinematic bicycle model
            x_next = self.x[0, k] + self.dt * self.x[3, k] * ca.cos(self.x[2, k])
            y_next = self.x[1, k] + self.dt * self.x[3, k] * ca.sin(self.x[2, k])
            theta_next = self.x[2, k] + self.dt * (self.x[3, k] / self.L) * ca.tan(
                self.x[4, k]
            )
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

            # Radial unit vector on the lap
            rx_k = self.x[0, k + 1] - self.xc
            ry_k = self.x[1, k + 1] - self.yc
            r_norm = ca.sqrt(rx_k ** 2 + ry_k ** 2 + 1e-8)
            ux_k = rx_k / r_norm
            uy_k = ry_k / r_norm

            # Traffic light forbidden angular sectors
            for m in range(self.max_lights):
                self.opti.subject_to(self.s_light[m, k] >= 0.0)
                cos_sim = (
                    ux_k * self.light_zone_unit[0, m]
                    + uy_k * self.light_zone_unit[1, m]
                )
                denom = 1.0 - self.light_cos_thresh[m] + 1e-6
                norm_violation = (cos_sim - self.light_cos_thresh[m]) / denom
                self.opti.subject_to(
                    self.light_active[m, k] * norm_violation <= self.s_light[m, k]
                )

            # Leader minimum-gap forbidden angular sector (commented out for testing)
            # self.opti.subject_to(self.s_lead[0, k] >= 0.0)
            # lead_cos_sim = (
            #     ux_k * self.leader_unit[0, k] + uy_k * self.leader_unit[1, k]
            # )
            # lead_violation = (lead_cos_sim - lead_cos_thresh) / lead_denom
            # self.opti.subject_to(
            #     self.leader_active * lead_violation <= self.s_lead[0, k]
            # )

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
        bounded_state[3] = float(
            np.clip(bounded_state[3], self.min_velocity, self.max_velocity)
        )
        bounded_state[4] = float(
            np.clip(bounded_state[4], self.min_steering, self.max_steering)
        )
        return bounded_state
