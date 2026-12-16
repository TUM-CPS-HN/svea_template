"""Closed-loop tests of acc.AccFollower (no ROS needed).

    python3 -m pytest src/custom_svea_examples/tests/test_acc_follower.py

A tiny simulation: two cars drive along a 10 m x 10 m square lap. We only
simulate how far along the lap each car is (no steering), which is all the
speed logic looks at. The follower's real speed follows the speed reference
with a small delay, like the real car with its speed loop and ESC.

What we check (Tutorial 3, Tasks 1 and 3):
  - the gap is measured right (straights, across the lap start, overlap)
  - the follower settles at the desired gap behind a steady leader
  - it stays behind a leader that brakes as hard as it can
  - it stops if the leader goes silent, and waits if it never heard it
  - it stops at a red light ON ITS OWN, even with the leader far ahead
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from custom_svea_examples.acc import AccFollower, AccParams, desired_gap  # noqa: E402
from custom_svea_examples.lap_path import LapPath  # noqa: E402
from custom_svea_examples.traffic_rules import CarSize, TrafficLights  # noqa: E402

PATH = LapPath([[0, 0], [10, 0], [10, 10], [0, 10]], corner_radius=0.8)
CAR = CarSize()
DT = 0.05            # control period [s] (20 Hz, as in the node)
LAG = 0.25           # [s] how slowly the real speed follows the reference


def make(lights=None, **params):
    return AccFollower(PATH, AccParams(**params), CAR, lights)


def place(f, s_follower, s_leader, v_leader=0.0, now=0.0, v=0.0):
    """Put both cars on the lap (by arc length) and run one step."""
    x, y = PATH.xy(s_follower)
    f.on_leader(*PATH.xy(s_leader), v_leader, now)
    return f.step(float(x), float(y), v, now, DT)


def drive(f, s_f, s_l, leader_speed, T, v_f=0.0, leader_heard_until=math.inf,
          light=None):
    """Simulate T seconds.

    leader_speed(t) -> the leader's speed at time t (it just follows that)
    leader_heard_until: after this time the leader's odometry stops arriving
    light: optional function (t, tl) that updates the TrafficLights
    Returns a dict of arrays: t, s_f, s_l, v_f, v_ref, gap, mode.
    """
    log = {k: [] for k in ["t", "s_f", "s_l", "v_f", "v_ref", "gap", "mode"]}
    v_l, t = leader_speed(0.0), 0.0
    while t < T:
        if light is not None:
            light(t, f.lights)
        if t <= leader_heard_until:
            f.on_leader(*PATH.xy(s_l), v_l, t)
        x, y = PATH.xy(s_f)
        out = f.step(float(x), float(y), v_f, t, DT)
        # follower's real speed lags its reference; both cars move
        v_f += DT / LAG * (out["v_ref"] - v_f)
        s_f += v_f * DT
        v_l = leader_speed(t)
        s_l += v_l * DT
        t += DT
        for k, val in [("t", t), ("s_f", s_f), ("s_l", s_l), ("v_f", v_f),
                       ("v_ref", out["v_ref"]), ("gap", out["gap"]), ("mode", out["mode"])]:
            log[k].append(val)
    return {k: (np.array(v) if k != "mode" else v) for k, v in log.items()}


def true_gap(log):
    """Bumper gap from the simulated positions (not from the follower's own
    measurement), so a measuring bug can't hide a crash."""
    return log["s_l"] - log["s_f"] - CAR.length


# --------------------------------------------------------------------------
# measuring the gap
# --------------------------------------------------------------------------

def test_gap_on_a_straight():
    f = make()
    place(f, s_follower=3.0, s_leader=5.5)
    assert f.gap() == pytest.approx(2.5 - CAR.length, abs=0.02)


def test_gap_across_the_start_of_the_lap():
    # follower 1 m before the lap's s = 0, leader 1.5 m after it
    f = make()
    place(f, s_follower=PATH.length - 1.0, s_leader=1.5)
    assert f.gap() == pytest.approx(2.5 - CAR.length, abs=0.02)


def test_overlapping_cars_give_a_negative_gap_and_zero_speed():
    # leader's centre 0.3 m BEHIND ours: that is a crash, not "a lap ahead"
    f = make()
    out = place(f, s_follower=5.0, s_leader=4.7, v=0.3)
    assert f.gap() < 0
    assert out["v_safe"] == 0.0


# --------------------------------------------------------------------------
# Task 1: following
# --------------------------------------------------------------------------

def test_settles_at_the_desired_gap_behind_a_steady_leader():
    f = make()
    log = drive(f, s_f=2.0, s_l=6.0, leader_speed=lambda t: 0.5, T=60.0)
    last = slice(-100, None)                              # last 5 s
    assert np.mean(log["v_f"][last]) == pytest.approx(0.5, abs=0.02)
    assert np.mean(log["gap"][last]) == pytest.approx(desired_gap(0.5, f.p), abs=0.05)


def test_far_leader_means_cruise_and_smooth_start():
    f = make()
    log = drive(f, s_f=2.0, s_l=20.0, leader_speed=lambda t: 0.8, T=20.0)
    assert log["v_ref"][-1] == pytest.approx(f.p.cruise_velocity)
    # the reference never grows faster than max_accel
    assert np.max(np.diff(log["v_ref"])) <= f.p.max_accel * DT + 1e-9


def test_adapts_when_the_leader_slows_down():
    # leader goes 0.5 m/s, then 0.25 m/s from t = 40 s
    f = make()
    log = drive(f, s_f=2.0, s_l=4.0, leader_speed=lambda t: 0.5 if t < 40 else 0.25, T=90.0)
    last = slice(-100, None)
    assert np.mean(log["v_f"][last]) == pytest.approx(0.25, abs=0.02)
    assert np.mean(log["gap"][last]) == pytest.approx(desired_gap(0.25, f.p), abs=0.05)
    assert np.min(true_gap(log)) > f.p.min_gap


def test_no_crash_when_the_leader_brakes_as_hard_as_it_can():
    # settle behind a 0.5 m/s leader, then the leader stops at 2 m/s^2
    def leader(t):
        return 0.5 if t < 30 else max(0.0, 0.5 - 2.0 * (t - 30))
    f = make()
    log = drive(f, s_f=2.0, s_l=4.0, leader_speed=leader, T=45.0)
    assert np.min(true_gap(log)) >= f.p.min_gap
    # and it ends up standing about d0 behind
    assert log["v_f"][-1] == pytest.approx(0.0, abs=0.01)
    assert true_gap(log)[-1] == pytest.approx(f.p.standstill_gap, abs=0.1)


def test_stops_when_the_leader_goes_silent():
    # leader keeps driving but its odometry stops arriving at t = 20 s
    f = make()
    log = drive(f, s_f=2.0, s_l=4.0, leader_speed=lambda t: 0.5, T=30.0,
                leader_heard_until=20.0)
    assert log["mode"][-1] == "leader lost"
    assert log["v_f"][-1] == pytest.approx(0.0, abs=0.01)


def test_waits_if_it_never_heard_from_the_leader():
    f = make()
    x, y = PATH.xy(2.0)
    for k in range(40):
        out = f.step(float(x), float(y), 0.0, k * DT, DT)
    assert out["mode"] == "waiting for leader" and out["v_ref"] == 0.0


# --------------------------------------------------------------------------
# Task 3: lights win over following
# --------------------------------------------------------------------------

LIGHT_S = PATH.project(6.0, 0.0)          # a light on the bottom edge


def light_lights():
    return TrafficLights(PATH, ["light_a"], [6.0, 0.0], CAR)


def test_follower_stops_at_red_on_its_own_with_the_leader_far_ahead():
    # the leader is already 6 m past the light and driving away; the light is
    # red for the follower. Spacing alone would say "cruise" - the light wins.
    def red(t, tl):
        tl.update_state("light_a", "Rd", t)
        tl.update_time_left("light_a", 100.0, t)
    f = make(lights=light_lights())
    log = drive(f, s_f=LIGHT_S - 4.0, s_l=LIGHT_S + 6.0, leader_speed=lambda t: 0.5,
                T=25.0, light=red)
    front = log["s_f"] + CAR.car_front
    assert np.max(front) < LIGHT_S                      # never reached the light
    assert np.max(front) > LIGHT_S - 0.35               # but stopped close to the line
    assert log["v_f"][-1] == pytest.approx(0.0, abs=0.01)
    assert "stop for light" in log["mode"]


def test_follower_goes_again_when_the_light_turns_green():
    # the real cycle of traffic_light.py: red until 13 s, yellow-green until
    # 15 s, then 5 s of green, then yellow-red
    def light(t, tl):
        if t < 13:
            state, left = "Rd", 13.0 - t
        elif t < 15:
            state, left = "YG", 15.0 - t
        elif t < 20:
            state, left = "Gr", 20.0 - t
        else:
            state, left = "YR", 22.0 - t
        tl.update_state("light_a", state, t)
        tl.update_time_left("light_a", left, t)
    f = make(lights=light_lights())
    log = drive(f, s_f=LIGHT_S - 4.0, s_l=LIGHT_S + 6.0, leader_speed=lambda t: 0.5,
                T=25.0, light=light)
    passed = log["s_f"] - CAR.car_rear > LIGHT_S        # whole car past the light
    assert passed[-1]
    assert np.min(log["t"][passed]) > 15.0              # but only after it turned green
    assert np.min(log["t"][passed]) < 20.0              # and before green ended


def test_clearing_a_light_never_drives_into_the_leader():
    # the follower is ON the light when it turns yellow ("clear" mode wants
    # to speed up), but the leader stands just past it: the collision limit wins
    tl = light_lights()
    tl.update_state("light_a", "YR", 0.0)
    tl.update_time_left("light_a", 1.5, 0.0)
    f = make(lights=tl)
    out = place(f, s_follower=LIGHT_S, s_leader=LIGHT_S + CAR.length + 0.5, v=0.2)
    assert out["light_mode"] == "clear"
    assert out["target"] <= out["v_safe"] + 1e-9
