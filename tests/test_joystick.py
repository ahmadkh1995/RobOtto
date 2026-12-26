"""Steering by joystick, with a controller made of numbers."""
import numpy as np

from robotto.behaviour.robot import Robot
from robotto.joystick import Joystick, Pad, stick_of
from robotto.simulation import st


def pad(lx=0.0, ly=0.0, rx=0.0, rt=0.0, lt=0.0, *buttons):
    return Pad(lx, ly, rx, 0.0, lt, rt, frozenset(buttons))


class Controller:
    state = pad()

    def read(self):
        return self.state


def run(robot, joystick, seconds):
    for _ in range(int(seconds * 20)):
        joystick.update(robot)
        robot.step(1 / 20)


def test_stick_directions():
    assert not stick_of(pad(0.1, -0.1)).moving                      # a resting stick is never exactly centred
    assert stick_of(pad(ly=1.0)).forward > 0.99
    assert stick_of(pad(lx=1.0)).left < -0.99                       # stick to the right: move right
    assert stick_of(pad(rx=1.0)).turn < -0.99
    assert stick_of(pad(rt=1.0)).climb == 1.0


def test_it_only_listens_when_switched_on():
    robot, controller = Robot(), Controller()
    joystick = Joystick(controller)
    start = st['xy'].copy()
    controller.state = pad(ly=1.0)
    run(robot, joystick, 2)
    assert np.linalg.norm(st['xy'] - start) < 0.02
    joystick.toggle(robot)
    run(robot, joystick, 4)
    assert np.linalg.norm(st['xy'] - start) > 0.3 and not robot.fell
    controller.state = pad()
    run(robot, joystick, 3)
    stopped = st['xy'].copy()
    run(robot, joystick, 2)
    assert np.linalg.norm(st['xy'] - stopped) < 0.02


def test_the_menu_button_switches_it_and_a_lost_controller_stops_it():
    robot, controller = Robot(), Controller()
    joystick = Joystick(controller)
    controller.state = pad(0, 0, 0, 0, 0, 'start')
    run(robot, joystick, 0.5)
    assert joystick.on
    controller.state = pad(rx=1.0)
    run(robot, joystick, 2)
    controller.state = None
    run(robot, joystick, 3)
    facing = st['heading']
    run(robot, joystick, 2)
    assert abs(st['heading'] - facing) < 0.05 and not joystick.connected
