"""The robot carries out commands in the simulated room."""
import pytest

from harness import make_robot, do, held
from robotto.simulation import st


@pytest.fixture(scope='module')
def robot():
    return make_robot()


def test_pick_fly_land_put(robot):
    do(robot, 'walk to the table and pick up the banana')
    assert held(robot) == ['banana']
    do(robot, 'fly to the sofa')
    assert st['z'] > 0.8 and held(robot) == ['banana']
    do(robot, 'land')
    do(robot, 'put it on the sofa')
    assert held(robot) == []
