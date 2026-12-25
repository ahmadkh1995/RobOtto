"""The robot carries out commands in the simulated room."""
import pytest

from harness import make_robot, do, held
from robotto.simulation import st
from robotto.world.objects import find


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


def test_banana_is_held_by_force_and_feels_it(robot):
    do(robot, 'pick up the banana')
    assert held(robot) == ['banana']
    assert any(f > 0.02 for side in ('left', 'right') for f in robot.physics.touches(side))


def test_weak_grip_drops_the_banana(robot):
    assert held(robot) == ['banana']
    said = do(robot, 'grip weakly')
    do(robot, 'walk forward')
    assert held(robot) == []
    assert 'weak' in said
    thing = find('banana')
    for _ in range(40):
        robot.step(1 / 20)
    assert thing.pos[2] < 0.55                 # it fell under gravity onto something below
