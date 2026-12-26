"""The body obeys physics: it balances, walks, takes a shove, flies on its motors and can fall."""
import numpy as np
import pytest

from harness import make_robot, do
from robotto.simulation import st
from robotto.config import STAND_Z
from robotto.physics.body import LEG_TORQUE


@pytest.fixture(scope='module')
def robot():
    return make_robot()


def shove(robot, direction, impulse, seconds=6.0):
    """push for a tenth of a second, then watch; returns the largest lean in degrees"""
    body, dyn = robot.dynamics.body, robot.dynamics
    dyn.shove = [0.1, np.array([*direction, 0.0]) * impulse / 0.1]
    worst = 0.0
    for _ in range(int(seconds * 30)):
        robot.step(1 / 30)
        worst = max(worst, body.tilt())
    return np.degrees(worst)


def test_walks_and_turns_to_where_it_was_told(robot):
    for command in ('walk forward', 'turn left', 'walk back', 'turn right'):
        do(robot, command)
        assert not robot.fell
        assert np.linalg.norm(st['xy'] - robot.ref['xy']) < 0.03, command
    assert robot.dynamics.walker.steps_taken > 10


def test_motors_stay_within_their_limits(robot):
    do(robot, 'walk forward')
    for side, leg in robot.dynamics.body.legs.items():
        assert np.all(np.abs(robot.dynamics.body.d.qfrc_applied[leg.vadr]) <= LEG_TORQUE + 1e-9)


@pytest.mark.parametrize('direction', [(1, 0), (-1, 0), (0, 1), (0, -1)])
def test_takes_a_shove_while_standing(robot, direction):
    do(robot, 'stop')
    before = st['xy'].copy()
    assert shove(robot, direction, 6.0) > 0.1          # it really was pushed (the weight of the arms steadies it)
    assert not robot.fell
    assert np.linalg.norm(st['xy'] - before) < 0.05    # and came back


def test_flies_on_thrust_and_lands(robot):
    do(robot, 'fly')
    assert st['z'] > 1.6 and robot.dynamics.mode == 'air'
    weight = robot.dynamics.body.mass * 9.81
    assert robot.dynamics.flyer.thrust.sum() == pytest.approx(weight, rel=0.08)
    before = st['xy'].copy()
    shove(robot, (1, 0), 8.0, 5.0)
    assert np.linalg.norm(st['xy'] - before) < 0.1
    do(robot, 'land')
    assert not robot.fell and robot.dynamics.mode == 'ground'
    assert abs(st['z'] - STAND_Z) < 0.02
    assert robot.dynamics.flyer.thrust.max() == 0


def test_a_hard_shove_knocks_it_over_and_it_says_so(robot):
    shove(robot, (1, 0), 30.0, 3.0)
    assert robot.fell and 'fell' in ' '.join(robot.log)
    assert 'floor' in do(robot, 'walk forward')
    do(robot, 'stand up')
    assert not robot.fell and abs(st['z'] - STAND_Z) < 0.02
    do(robot, 'walk forward')
    assert not robot.fell
