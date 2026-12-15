"""Tests for the Task 2 leader's speed logic (leader_speed.LeaderSpeed).

    python3 -m pytest src/custom_svea_examples/tests/test_leader_speed.py

"The leader should stop before the light on red/yellow-red, and proceed
through on green/yellow-green, without ever crossing on red."
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from custom_svea_examples.lap_path import LapPath  # noqa: E402
from custom_svea_examples.leader_speed import LeaderSpeed  # noqa: E402
from custom_svea_examples.traffic_rules import (  # noqa: E402
    CarSize, TrafficLights, GREEN_TIME, RED_TIME, YELLOW_TIME, CYCLE_TIME)

PATH = LapPath([[0, 0], [10, 0], [10, 10], [0, 10]], corner_radius=0.8)
CAR = CarSize()
DT, LAG = 0.05, 0.25
LIGHT_S = PATH.project(6.0, 0.0)


def cycle(t, offset=0.0):
    """State and time left of a light that behaves like traffic_light.py,
    starting red at t = offset."""
    phases = [("Rd", RED_TIME), ("YG", YELLOW_TIME), ("Gr", GREEN_TIME), ("YR", YELLOW_TIME)]
    tc = (t - offset) % CYCLE_TIME
    for state, dur in phases:
        if tc < dur:
            return state, dur - tc
        tc -= dur


def drive(leader, s0, T, offset=0.0):
    """Leader alone on the lap for T seconds; returns arrays t, s, v and the
    light state at each step."""
    s, v, t = s0, 0.0, 0.0
    log = {k: [] for k in ["t", "s", "v", "state"]}
    while t < T:
        state, left = cycle(t, offset)
        if leader.lights is not None:
            leader.lights.update_state("light_a", state, t)
            leader.lights.update_time_left("light_a", left, t)
        x, y = PATH.xy(s)
        out = leader.step(float(x), float(y), v, t, DT)
        v += DT / LAG * (out["v_ref"] - v)
        s += v * DT
        t += DT
        for k, val in [("t", t), ("s", s), ("v", v), ("state", state)]:
            log[k].append(val)
    return {k: np.array(val) for k, val in log.items()}


def on_light(s):
    return (s + CAR.car_front > LIGHT_S) & (s - CAR.car_rear < LIGHT_S)


def test_without_lights_it_is_the_stock_constant_speed_leader():
    leader = LeaderSpeed(PATH, 0.5)
    log = drive(leader, s0=LIGHT_S - 5.0, T=20.0)
    assert np.allclose(log["v"][-20:], 0.5, atol=0.01)


def test_never_on_the_light_unless_it_is_green():
    # several laps, different light timings: whenever any part of the car is
    # on the light, the light must be green
    for offset in np.arange(0.0, CYCLE_TIME, 1.0):
        tl = TrafficLights(PATH, ["light_a"], [6.0, 0.0], CAR)
        log = drive(LeaderSpeed(PATH, 0.5, tl), s0=LIGHT_S - 5.0, T=200.0, offset=offset)
        here = on_light(log["s"] % PATH.length)
        assert here.any(), "the car never got to the light"
        assert set(log["state"][here]) == {"Gr"}, f"crossed on {set(log['state'][here])}"


def test_stops_at_red_and_goes_on_green():
    # light just turned red when the car is 3 m before it
    tl = TrafficLights(PATH, ["light_a"], [6.0, 0.0], CAR)
    log = drive(LeaderSpeed(PATH, 0.5, tl), s0=LIGHT_S - 3.0, T=20.0)
    stopped = log["v"] < 0.01
    assert stopped.any()                                  # it waited at the light ...
    # ... and pulled away within 1 s once it turned green (the first moments
    # of green it is still speeding up from 0, so v < 0.01 for a few steps)
    assert np.sum(stopped & (log["state"] == "Gr")) * DT < 1.0
    assert log["s"][-1] > LIGHT_S + CAR.car_rear          # and drove on afterwards
