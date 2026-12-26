"""An Xbox controller: reading it, and what its sticks and buttons do.

Windows gives every Xbox controller, on a cable or paired over Bluetooth, to programs through XInput,
which comes with Windows: nothing has to be installed.
"""
import ctypes
import time
from collections import namedtuple

import numpy as np

# sticks -1..1 (up and right are positive), triggers 0..1, buttons: the names of those held down
Pad = namedtuple('Pad', 'lx ly rx ry lt rt buttons')
# what the sticks ask of the robot, each -1..1
Stick = namedtuple('Stick', 'forward left turn climb head centre slow moving')

BITS = dict(up=0x0001, down=0x0002, left=0x0004, right=0x0008, start=0x0010, back=0x0020, lb=0x0100, rb=0x0200,
            a=0x1000, b=0x2000, x=0x4000, y=0x8000)
DEADZONE = 0.2                  # a stick at rest is never exactly in the middle
SEARCH_EVERY = 2.0              # seconds between looks for a controller that is not there


class _Gamepad(ctypes.Structure):
    _fields_ = [('buttons', ctypes.c_ushort), ('lt', ctypes.c_ubyte), ('rt', ctypes.c_ubyte),
                ('lx', ctypes.c_short), ('ly', ctypes.c_short), ('rx', ctypes.c_short), ('ry', ctypes.c_short)]


class _State(ctypes.Structure):
    _fields_ = [('packet', ctypes.c_uint), ('pad', _Gamepad)]


class _Motors(ctypes.Structure):
    _fields_ = [('low', ctypes.c_ushort), ('high', ctypes.c_ushort)]


class XInput:
    def __init__(self):
        for name in ('xinput1_4', 'xinput1_3', 'xinput9_1_0'):
            try:
                self.dll = ctypes.windll.LoadLibrary(name)
                break
            except (OSError, AttributeError):
                continue
        else:
            raise OSError('XInput is not available')
        self.slot, self.next_search = None, 0.0

    def read(self):
        """the controller's state now, or None if there is none"""
        state = _State()
        if self.slot is None:
            if time.time() < self.next_search:
                return None
            self.next_search = time.time() + SEARCH_EVERY
            self.slot = next((i for i in range(4) if self.dll.XInputGetState(i, ctypes.byref(state)) == 0), None)
            if self.slot is None:
                return None
        if self.dll.XInputGetState(self.slot, ctypes.byref(state)) != 0:        # switched off or out of range
            self.slot = None
            return None
        p = state.pad
        return Pad(p.lx / 32767, p.ly / 32767, p.rx / 32767, p.ry / 32767, p.lt / 255, p.rt / 255,
                   frozenset(name for name, bit in BITS.items() if p.buttons & bit))

    def rumble(self, strength):
        if self.slot is not None:
            power = int(65535 * strength)
            self.dll.XInputSetState(self.slot, ctypes.byref(_Motors(power, power)))


def dead(*axes):
    """a stick's (x, y), with nothing near the middle and full range outside it"""
    size = float(np.linalg.norm(axes))
    if size < DEADZONE:
        return (0.0,) * len(axes)
    gain = min((size - DEADZONE) / (0.95 - DEADZONE), 1.0) / size
    return tuple(float(a * gain) for a in axes)


def stick_of(pad):
    side, forward = dead(pad.lx, pad.ly)
    turn, = dead(pad.rx)
    climb = (pad.rt if pad.rt > 0.1 else 0.0) - (pad.lt if pad.lt > 0.1 else 0.0)
    head = ('left' in pad.buttons) - ('right' in pad.buttons)
    centre = 'up' in pad.buttons
    moving = bool(forward or side or turn or climb or head or centre)
    return Stick(forward, -side, -turn, climb, head, centre, 'lb' in pad.buttons, moving)


class Joystick:
    def __init__(self, reader=None):
        self.problem = None
        if reader is None:
            try:
                reader = XInput()
            except OSError:
                self.problem = 'Joystick control works on Windows only.'
        self.reader, self.on, self.connected = reader, False, False
        self.held, self.bumps, self.rumble_until = frozenset(), 0, 0.0

    def status(self):
        return dict(on=self.on, connected=self.connected, problem=self.problem)

    def toggle(self, robot):
        if self.problem:
            robot.tell(self.problem)
            return
        self.on = not self.on
        self.bumps = robot.bumps
        if not self.on:
            robot.steer(None)
            self.rumble(0.0)
            robot.tell('Joystick control is off.')
        elif self.connected:
            robot.tell('Joystick control is on.')
        else:
            robot.tell('Joystick control is on, but I do not find a controller yet.')

    def rumble(self, strength):
        if self.reader is not None and hasattr(self.reader, 'rumble'):
            self.reader.rumble(strength)

    def update(self, robot):
        """call once a frame: reads the controller and passes on what it says"""
        if self.reader is None:
            return
        pad = self.reader.read()
        self.connected = pad is not None
        pressed = pad.buttons if pad else frozenset()
        new, self.held = pressed - self.held, pressed
        if 'start' in new:                      # the menu button switches it on and off from the controller
            self.toggle(robot)
        if not self.on:
            return
        if pad is None:                         # the controller has gone: stand still
            robot.steer(None)
            return
        if 'b' in new:
            robot.command('stop')
        if 'y' in new:
            robot.order('land' if robot.air else 'takeoff')
        if 'a' in new:
            robot.order('pick_ahead')
        if 'x' in new:
            robot.order('put_down', things=[])
        if 'back' in new:
            robot.order('stand_up')
        if 'down' in new:
            robot.order('see')
        robot.steer(stick_of(pad))
        if robot.bumps != self.bumps:           # a short buzz: something is in the way
            self.bumps, self.rumble_until = robot.bumps, time.time() + 0.25
            self.rumble(0.5)
        elif self.rumble_until and time.time() > self.rumble_until:
            self.rumble_until = 0.0
            self.rumble(0.0)
