"""Unit tests for traffic_rules.TrafficLights (no ROS needed).

    python3 -m pytest src/custom_svea_examples/tests/test_traffic_lights.py

TrafficLights is the piece both Tutorial 3 cars use to obey the lights: it
remembers what every light shows and turns that into a speed limit for one
car driving the lap.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from custom_svea_examples.lap_path import LapPath  # noqa: E402
from custom_svea_examples.traffic_rules import CarSize, TrafficLights, stop_speed  # noqa: E402

# A simple 10 m x 10 m square lap, driven counter-clockwise. The bottom edge
# (y = 0, driving in +x) is a long straight we can put cars and lights on.
PATH = LapPath([[0, 0], [10, 0], [10, 10], [0, 10]], corner_radius=0.8)
CAR = CarSize()                          # front 0.45 m, rear 0.25 m, stop gap 0.2 m
LIGHT_X = 6.0                            # one light on the bottom edge


def s_at(x):
    """Arc length of the point (x, 0) on the bottom edge."""
    return PATH.project(x, 0.0)


def lights(state=None, left=None, now=0.0):
    """A TrafficLights with one light at (LIGHT_X, 0), optionally already
    told its state at time `now`."""
    tl = TrafficLights(PATH, ["light_a"], [LIGHT_X, 0.0], CAR)
    if state is not None:
        tl.update_state("light_a", state, now)
        tl.update_time_left("light_a", left, now)
    return tl


S_LIGHT = s_at(LIGHT_X)
S_STOP = S_LIGHT - CAR.car_front - CAR.stop_gap     # car centre at the stop point


# --------------------------------------------------------------------------
# where is the light, as seen from the car?
# --------------------------------------------------------------------------

def test_light_is_projected_onto_the_lap():
    tl = lights()
    assert tl.lights["light_a"]["s"] == pytest.approx(S_LIGHT, abs=0.02)


def test_light_counts_until_the_rear_bumper_is_past():
    tl = lights()
    # centre 0.1 m past the light: the rear (0.25 m behind) is still on it,
    # so this lap's light must still be the one we care about
    assert tl.next_occurrence(S_LIGHT, S_LIGHT + 0.1) == pytest.approx(S_LIGHT)
    # centre 0.3 m past: the whole car is past, next time is one lap later
    assert tl.next_occurrence(S_LIGHT, S_LIGHT + 0.3) == pytest.approx(S_LIGHT + PATH.length)


def test_light_ahead_on_a_later_lap():
    # positions keep growing lap after lap; the light must follow
    tl = lights()
    s_car = S_LIGHT - 2.0 + 3 * PATH.length
    assert tl.next_occurrence(S_LIGHT, s_car) == pytest.approx(S_LIGHT + 3 * PATH.length)


# --------------------------------------------------------------------------
# the speed limit
# --------------------------------------------------------------------------

def test_red_ahead_caps_speed_near_the_stop_point():
    tl = lights("Rd", 4.0)
    v, mode = tl.limit(S_STOP - 0.1, 0.6, 0.6, now=0.1)
    # the cap: speed from which the car (0.3 s reaction, then 0.8 m/s^2)
    # still stops within the 0.1 m left to the stop point
    assert mode == "stop" and v == pytest.approx(stop_speed(0.1, 0.8, 0.3), abs=1e-6)


def test_stop_speed_accounts_for_the_reaction_time():
    # without reaction time it is the textbook sqrt(2 a d) ...
    assert stop_speed(0.5, 0.8) == pytest.approx((2 * 0.8 * 0.5) ** 0.5)
    # ... with it, lower: the car first rolls on before braking
    v = stop_speed(0.5, 0.8, 0.3)
    assert v < (2 * 0.8 * 0.5) ** 0.5
    assert v * 0.3 + v * v / (2 * 0.8) == pytest.approx(0.5)
    assert stop_speed(-0.1, 0.8, 0.3) == 0.0


def test_red_far_away_changes_nothing():
    tl = lights("Rd", 4.0)
    assert tl.limit(S_STOP - 8.0, 0.6, 0.6, now=0.1) == (0.6, None)


def test_green_with_plenty_of_time_lets_us_through():
    tl = lights("Gr", 4.5)
    assert tl.limit(S_STOP - 0.5, 0.5, 0.5, now=0.1) == (0.5, None)


def test_silent_light_is_treated_as_red():
    # no message ever received (light node not started yet)
    tl = lights()
    v, mode = tl.limit(S_STOP - 0.1, 0.6, 0.6, now=0.0)
    assert mode == "stop" and v < 0.6


def test_light_that_went_silent_is_treated_as_red_again():
    tl = lights("Gr", 4.5, now=0.0)
    assert tl.fresh("light_a", 0.5)
    assert not tl.fresh("light_a", 1.5)              # > stale_after = 1 s
    assert tl.seen("light_a", 1.5) == TrafficLights.UNKNOWN
    v, mode = tl.limit(S_STOP - 0.1, 0.6, 0.6, now=1.5)
    assert mode == "stop"


def test_car_on_the_light_when_it_turns_yellow_speeds_up_to_clear():
    tl = lights("YR", 1.8)
    v, mode = tl.limit(S_LIGHT, 0.2, 0.2, now=0.1)    # centre right on the light
    assert mode == "clear" and v == tl.v_boost


# --------------------------------------------------------------------------
# "is the car on a light that isn't green?" (the safety monitor)
# --------------------------------------------------------------------------

def test_on_light_uses_both_bumpers():
    tl = lights("Rd", 3.0)
    assert tl.on_light(S_LIGHT - CAR.car_front + 0.01)      # front bumper just over
    assert not tl.on_light(S_LIGHT - CAR.car_front - 0.01)  # front just before
    assert tl.on_light(S_LIGHT + CAR.car_rear - 0.01)       # rear still on it
    assert not tl.on_light(S_LIGHT + CAR.car_rear + 0.01)   # whole car past


def test_violations_strict_and_red_only():
    tl = lights("YR", 1.0)
    on = S_LIGHT                                             # car on the light
    assert tl.violations(on, strict=True) == [("light_a", "YR")]   # yellow counts
    assert tl.violations(on, strict=False) == []                    # but it isn't red
    tl.update_state("light_a", "Gr", 0.2)
    assert tl.violations(on) == []                                  # green is fine


def test_next_light_reports_distance_from_the_front_bumper():
    tl = lights("Rd", 3.0)
    name, d, state, left = tl.next_light(S_LIGHT - 2.0, now=0.1)
    assert name == "light_a" and state == "Rd" and left == 3.0
    assert d == pytest.approx(2.0 - CAR.car_front)


def test_silent_light_is_not_reported_as_a_violation():
    # no light node running (Task 1): nothing to violate
    tl = lights()
    assert tl.on_light(S_LIGHT) == [("light_a", None)]
    assert tl.violations(S_LIGHT) == []
