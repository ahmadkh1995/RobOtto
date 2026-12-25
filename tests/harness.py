"""Runs the robot without a window: each command is carried out to the end in simulated time."""
import mujoco

from robotto.behaviour.robot import Robot
from robotto.config import CW, CH
from robotto.perception.segmentation import visible
from robotto.simulation import m, d, st


def make_robot(eyes=False):
    robot = Robot()
    if eyes:                                   # needs OpenGL
        seg = mujoco.Renderer(m, CH, CW)
        seg.enable_segmentation_rendering()
        robot.look_around = lambda: visible(seg)
    return robot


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
