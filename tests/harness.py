"""Runs the robot without a window: each command is carried out to the end in simulated time, with its
senses, SLAM and the camera working as they do in the program."""
import os
import sys

if sys.platform.startswith('linux'):
    os.environ.setdefault('MUJOCO_GL', 'egl')          # draw the camera pictures without a screen
import mujoco

from robotto.behaviour.robot import Robot
from robotto.config import CW, CH, STAND_Z
from robotto.senses import Senses
from robotto.simulation import m
from robotto.slam.feed import Feed
from robotto.slam.worker import Local

_renderers = []


def make_robot():
    robot = Robot()
    if not _renderers:
        _renderers.extend(mujoco.Renderer(m, CH, CW) for _ in range(2))
        _renderers[1].enable_depth_rendering()
    feed = Feed(STAND_Z, Local(STAND_Z))
    Senses(robot, feed, *_renderers)
    robot.look_around = feed.names
    return robot


def step(robot, dt):
    robot.step(dt)
    robot.senses.step(dt)


def wait(robot, seconds, dt=1 / 20):
    for _ in range(int(seconds / dt)):
        step(robot, dt)


def do(robot, command, limit=150.0, dt=1 / 20):
    robot.say.clear()
    robot.command(command)
    t = 0.0
    while (robot.actions or robot.current or robot.seg) and t < limit:
        step(robot, dt)
        t += dt
    assert t < limit, f'"{command}" did not finish'
    return ' / '.join(robot.say)


def held(robot):
    return sorted(thing.name for thing in robot.carried)
