"""The things the robot picks up obey physics: only the grip of the fingers holds them."""
import pytest

from harness import make_robot, do, held
from robotto.world.objects import find


@pytest.mark.parametrize('name', ['bottle', 'bowl'])          # one for a one-handed and one for a two-handed grip
def test_thing_is_carried_by_grip_and_falls_when_let_go(name):
    robot = make_robot()
    do(robot, f'pick up the {name}')
    assert held(robot) == [name]
    do(robot, 'walk to the sofa', limit=250)
    assert held(robot) == [name] and not robot.fell
    thing = find(name)
    high = thing.pos[2]
    do(robot, 'put it down')
    for _ in range(40):
        robot.step(1 / 20)
    assert held(robot) == [] and thing.pos[2] < high - 0.2
