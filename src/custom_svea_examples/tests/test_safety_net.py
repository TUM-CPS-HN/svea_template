"""Checks of eco_planner.safety_net in specific situations (no ROS needed).

    python3 -m pytest src/custom_svea_examples/tests/test_safety_net.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from custom_svea_examples.eco_planner import PlannerConfig, safety_net  # noqa: E402

CFG = PlannerConfig()          # front 0.45 m, rear 0.25 m, stop gap 0.2 m
L = 10.0                       # light position
STOP = L - CFG.car_front - CFG.stop_gap   # car centre position at the stop point (9.35)


def net(s_car, v, v_cmd, state, left):
    return safety_net(s_car, v, v_cmd, [(L, state, left)], CFG, v_boost=1.4)


def test_on_light_when_green_ends_speeds_up_to_clear():
    # front already past the light, green has 0.5 s left, plan says crawl
    v_cmd, mode = net(L - 0.1, 0.3, 0.2, "Gr", 0.5)
    assert mode == "clear" and v_cmd == 1.4


def test_on_light_after_it_turned_yellow_speeds_up():
    v_cmd, mode = net(L, 0.2, 0.1, "YR", 1.8)
    assert mode == "clear"


def test_too_late_to_cross_before_green_ends_stops():
    # 1 s of green left: cannot clear with margin, so it must be able to stop.
    # 0.3 m before the stop point at 0.6 m/s it still can (needs 0.23 m): no change yet
    v_cmd, mode = net(STOP - 0.3, 0.6, 0.6, "Gr", 1.0)
    assert mode is None and v_cmd == 0.6
    # 0.1 m before it, speed is capped so it still stops in time
    v_cmd, mode = net(STOP - 0.1, 0.6, 0.6, "Gr", 1.0)
    assert mode == "stop" and v_cmd <= 0.41


def test_red_ahead_caps_speed_near_stop_point():
    v_cmd, mode = net(STOP - 0.1, 0.8, 0.8, "Rd", 3.0)
    assert mode == "stop" and v_cmd <= 0.41


def test_red_far_away_does_nothing():
    v_cmd, mode = net(STOP - 5.0, 0.8, 0.8, "Rd", 3.0)
    assert mode is None and v_cmd == 0.8


def test_waiting_at_line_goes_when_green_starts():
    v_cmd, mode = net(STOP, 0.0, 0.5, "Gr", 5.0)
    assert mode is None and v_cmd == 0.5


def test_arriving_just_after_green_starts_is_allowed():
    # yellow-green with 0.3 s left, car arrives in ~0.6 s at 0.8 m/s
    v_cmd, mode = net(STOP - 0.5, 0.8, 0.8, "YG", 0.3)
    assert mode is None and v_cmd == 0.8


def test_light_already_cleared_is_ignored():
    v_cmd, mode = net(L + CFG.car_rear + 0.1, 0.5, 0.5, "Rd", 3.0)
    assert mode is None and v_cmd == 0.5


def test_rolled_past_the_stop_point_at_red_stops_before_the_light():
    # front bumper 0.1 m past the stop point (0.1 m before the light), light
    # red: the car can still stop with hard braking, so it must NOT "commit"
    # and drive through the red light
    v_cmd, mode = net(STOP + 0.1, 0.3, 0.6, "Rd", 3.0)
    assert mode == "stop" and v_cmd == 0.0


def test_waiting_car_that_crept_past_the_stop_point_does_not_creep_on():
    # standing 0.1 m past the stop point while the light is yellow-green:
    # no creeping toward the light at all, wait for green
    v_cmd, mode = net(STOP + 0.1, 0.0, 0.1, "YG", 1.0)
    assert v_cmd == 0.0 and mode == "stop"
    # once it is green it may go
    v_cmd, mode = net(STOP + 0.1, 0.0, 0.1, "Gr", 5.0)
    assert v_cmd > 0.0


def test_rolled_past_the_stop_point_too_fast_to_stop_clears():
    # same place but 1 m/s: cannot stop in 5 cm, so getting off is safer
    v_cmd, mode = net(STOP + 0.1, 1.0, 1.0, "YR", 1.5)
    assert mode == "clear"
