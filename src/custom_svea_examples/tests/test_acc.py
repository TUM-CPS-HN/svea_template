"""Unit tests for the ACC law and its limits (custom_svea_examples/acc.py).

No ROS needed:
    python3 -m pytest src/custom_svea_examples/tests/test_acc.py

Each test checks one requirement from Tutorial 3, Task 1:
  - converge to a steady cruise speed when the leader is far ahead
  - close a big gap smoothly, not aggressively
  - slow down with the CLOSING SPEED, not only with the gap size
  - respect max_velocity and max_accel / max_decel
plus the safety layers we added on top (collision limit, speed loop).
"""
import math
import os
import sys

import pytest

# Make "custom_svea_examples" importable without building the ROS package.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from custom_svea_examples.acc import (  # noqa: E402
    AccParams, SpeedPI, SpeedRamp, desired_gap, safe_speed, spacing_speed)

P = AccParams()      # the defaults: d0 = 0.6 m, h = 1 s, cruise 0.6 m/s, ...


# --------------------------------------------------------------------------
# desired gap
# --------------------------------------------------------------------------

def test_desired_gap_grows_with_speed():
    # d_des = d0 + h * v: 0.6 m when stopped, 1.1 m at 0.5 m/s
    assert desired_gap(0.0, P) == pytest.approx(0.6)
    assert desired_gap(0.5, P) == pytest.approx(1.1)


def test_desired_gap_ignores_negative_speed_noise():
    # odometry may say -0.01 m/s at standstill: the gap must not shrink below d0
    assert desired_gap(-0.05, P) == pytest.approx(P.standstill_gap)


# --------------------------------------------------------------------------
# the spacing law
# --------------------------------------------------------------------------

def test_far_ahead_leader_means_cruise():
    # leader 20 m ahead: the follower just drives its set speed
    assert spacing_speed(20.0, 0.6, 0.5, P) == pytest.approx(P.cruise_velocity)


def test_faster_leader_does_not_drag_us_above_cruise():
    # like a real ACC: never above the set speed, even behind a fast leader
    assert spacing_speed(1.6, 0.6, 1.0, P) == pytest.approx(P.cruise_velocity)


def test_at_the_desired_gap_we_match_the_leader():
    # gap exactly d0 + h*v and same speed: no reason to change anything
    v = 0.5
    assert spacing_speed(desired_gap(v, P), v, v, P) == pytest.approx(v)


def test_big_gap_is_closed_at_a_capped_speed():
    # 5 m too far back, leader at 0.2 m/s: at most 0.3 m/s faster than it,
    # not "as fast as possible"
    p = AccParams(cruise_velocity=1.0)
    v = spacing_speed(desired_gap(0.2, p) + 5.0, 0.2, 0.2, p)
    assert v == pytest.approx(0.2 + p.max_closing_speed)


def test_too_close_means_slower_than_the_leader():
    # 0.3 m closer than wanted: drop below the leader's speed to open the gap
    v = spacing_speed(desired_gap(0.5, P) - 0.3, 0.5, 0.5, P)
    assert v < 0.5
    assert v == pytest.approx(0.5 - P.k_gap * 0.3)


def test_closing_speed_slows_us_down_before_the_gap_is_small():
    # SAME gap (the desired one), but in one case the leader is braking
    # (0.2 m/s while we do 0.5): we must already slow down a lot
    gap = desired_gap(0.5, P)
    steady = spacing_speed(gap, 0.5, 0.5, P)
    closing = spacing_speed(gap, 0.5, 0.2, P)
    assert closing < steady - 0.25          # proportional to the closing speed (0.3)


def test_leader_stopped_close_ahead_means_stop():
    # leader stands 0.5 m ahead (closer than d0 = 0.6 m): ask for speed <= 0
    assert spacing_speed(0.5, 0.0, 0.0, P) <= 0.0


# --------------------------------------------------------------------------
# collision limit
# --------------------------------------------------------------------------

def test_safe_speed_is_zero_when_already_too_close():
    assert safe_speed(P.min_gap, 0.0, P) == 0.0
    assert safe_speed(0.1, 0.0, P) == 0.0


def test_from_safe_speed_we_can_really_stop_in_time():
    # stopping distance at v_safe (reaction + braking) must fit the room
    gap, v_lead = 2.0, 0.4
    v = safe_speed(gap, v_lead, P)
    stop = v * P.reaction_time + v * v / (2 * P.max_decel)
    room = gap - P.min_gap + v_lead ** 2 / (2 * P.leader_max_decel)
    assert stop == pytest.approx(room)


def test_moving_leader_allows_more_speed_than_a_stopped_one():
    assert safe_speed(1.0, 0.5, P) > safe_speed(1.0, 0.0, P)


def test_safe_speed_does_not_limit_normal_following():
    # steady following at 0.5 m/s with the desired gap: the hard limit must be
    # well above 0.5, otherwise it would fight the comfortable law
    assert safe_speed(desired_gap(0.5, P), 0.5, P) > 0.8


# --------------------------------------------------------------------------
# SpeedRamp: smooth commands, hard braking only for hard limits
# --------------------------------------------------------------------------

def test_ramp_limits_speeding_up():
    r = SpeedRamp(0.4, 0.8, 2.0)
    v, _ = r.step(1.0, 0.1)
    assert v == pytest.approx(0.04)          # 0.4 m/s^2 * 0.1 s


def test_ramp_limits_normal_braking():
    r = SpeedRamp(0.4, 0.8, 2.0, v0=0.6)
    v, emergency = r.step(0.0, 0.1)
    assert v == pytest.approx(0.52) and not emergency


def test_ramp_brakes_harder_only_for_a_hard_limit():
    r = SpeedRamp(0.4, 0.8, 2.0, v0=0.6)
    v, emergency = r.step(0.0, 0.1, hard_cap=0.0)
    assert v == pytest.approx(0.40) and emergency     # 2.0 m/s^2, not 0.8


def test_ramp_never_asks_for_reverse():
    r = SpeedRamp(0.4, 0.8, 2.0, v0=0.01)
    v, _ = r.step(-1.0, 0.1, hard_cap=0.0)
    assert v == 0.0


# --------------------------------------------------------------------------
# SpeedPI: the car only reaches ~79% of the command
# --------------------------------------------------------------------------

def test_pi_sends_exactly_zero_to_stand_still():
    pi = SpeedPI()
    pi.integral = 0.3
    assert pi.step(0.0, 0.1, 0.05) == 0.0 and pi.integral == 0.0


def test_pi_reaches_the_reference_on_a_car_that_only_does_79_percent():
    # plant like sim_svea: speed -> command / 1.27, first-order lag tau = 0.1 s
    pi, v, dt = SpeedPI(), 0.0, 0.05
    for _ in range(int(20 / dt)):
        cmd = pi.step(0.5, v, dt)
        v += dt / 0.1 * (cmd / 1.27 - v)
    assert v == pytest.approx(0.5, abs=0.01)
    assert cmd == pytest.approx(0.5 * 1.27, abs=0.02)
