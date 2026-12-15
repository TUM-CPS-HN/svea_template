"""Smoke test for scripts/acc_sim.py: one short run of each task.

Not a replacement for the sweep (python3 scripts/acc_sim.py), just a check
that the simulation still runs and the main promises hold:
  * the follower never gets closer than min_gap = 0.3 m,
  * the leader never enters a non-green light (tasks 2 and 3),
  * the follower never enters one in task 3 (it obeys the lights itself).
"""
import importlib.util
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "acc_sim", os.path.join(HERE, "..", "scripts", "acc_sim.py"))
acc_sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(acc_sim)


@pytest.mark.parametrize("task", [1, 2, 3])
def test_short_run_is_safe(task):
    r = acc_sim.run(acc_sim.Scenario(task=task, T=90.0, seed=task))
    assert r['min_gap'] > 0.3
    assert r['entries']['leader'] == 0
    if task == 3:
        assert r['entries']['follower'] == 0


def test_follower_stops_when_the_leader_goes_silent():
    r = acc_sim.run(acc_sim.Scenario(task=1, T=110.0, leader_silent_at=95.0), keep_log=True)
    log = r['log']
    assert log['mode'][-1] == "leader lost"
    assert abs(log['vb'][-1]) < 0.1          # stopped (up to sim speed noise)
    assert r['min_gap'] > 0.3
