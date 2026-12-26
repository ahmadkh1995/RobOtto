"""Runs the robot without a window: each command is carried out to the end in simulated time."""
from robotto.behaviour.robot import Robot


def make_robot():
    return Robot()


def do(robot, command, limit=150.0, dt=1 / 20):
    robot.say.clear()
    robot.command(command)
    t = 0.0
    while (robot.actions or robot.current or robot.seg) and t < limit:
        robot.step(dt)
        t += dt
    assert t < limit, f'"{command}" did not finish'
    return ' / '.join(robot.say)


def held(robot):
    return sorted(thing.name for thing in robot.carried)
