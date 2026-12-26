"""The simulation's side of the control centre: starts it, feeds it and collects its commands."""
import queue
import multiprocessing as mp
import numpy as np

from ..config import STAND_Z
from ..motion.arms import arms
from ..simulation import st
from .dashboard import run

DOING = dict(pick='Picking up', put_back='Putting back', put_down='Putting down', put_on='Putting on', bring='Bringing', goto='Going to',
             go='Moving', wander='Walking around', turn='Turning', takeoff='Taking off', land='Landing', height='Changing height',
             come='Coming to you', look='Looking', where='Looking for', see='Looking around', holding='Checking my hands', grip='Changing my grip',
             stand_up='Standing up', drive='Following the joystick', pick_ahead='Picking up what is in front')


def describe(action, info):
    things = info.get('things') or []
    target = info.get('thing') or info.get('support') or info.get('way') or ''
    words = DOING.get(action, action)
    if things:
        words += ' the ' + ' and the '.join(things)
    if target:
        words = words.replace('Putting on', 'Putting it on') + (' ' if action == 'go' else ' the ') + target
    return words


class Link:
    def __init__(self):
        context = mp.get_context('spawn')
        self.inbox, self.events, self.outbox = context.Queue(2), context.Queue(), context.Queue()
        self.process = context.Process(target=run, args=(self.inbox, self.events, self.outbox), daemon=True)
        self.process.start()
        self.reset_map, self.move_robot = False, False
        self.meter = None
        self.mute_clicks = 0
        self.joystick_clicks = 0

    def alive(self):
        return self.process.is_alive()

    def commands(self):
        """what was typed or clicked in the window since last time"""
        out = []
        while True:
            try:
                kind, value = self.outbox.get_nowait()
            except queue.Empty:
                return out
            if kind == 'command':
                out.append(value)
            elif kind == 'mute':
                self.mute_clicks += 1
            elif kind == 'joystick':
                self.joystick_clicks += 1
            elif kind == 'reset_map':
                self.reset_map = True
            elif kind == 'move_robot':
                self.move_robot = True

    def said(self, who, text):
        self.events.put((who, text))

    def microphone(self, meter):
        if meter != self.meter:
            self.meter = meter
            self.events.put(('mic', meter))

    def state(self, robot, mic, position):
        """the facts shown next to the pictures"""
        if robot.current is not None:
            task = describe(robot.current_name, robot.info)
        else:
            task = 'Hovering, waiting for you' if robot.air else 'Waiting for your command'
        body = robot.dynamics.body
        detail = 'Right now: ' + st['phase']
        if not robot.fell:
            detail += f'  ·  lean {np.degrees(body.tilt()):.0f}°'
            if st['z'] > STAND_Z + 0.02:
                detail += f'  ·  motors {robot.dynamics.flyer.thrust.mean() / body.thrust_max:.0%}'
            else:
                detail += f'  ·  steps {robot.dynamics.walker.steps_taken}'
        if robot.actions:
            detail += '\nNext: ' + ', then '.join(describe(a, i).lower() for a, i in robot.actions)
        x, y, height, status = position
        sure = dict(tracking='', starting=' (starting)', checking=' (checking)', lost=' (lost)')[status]
        detail += f"\nMy estimate: {x:+.1f}, {y:+.1f} m, height {max(height, 0):.1f} m{sure}"
        return dict(task=task, detail=detail, mode='Fallen' if robot.fell else 'Flying' if st['z'] > STAND_Z + 0.02 else 'On the ground',
                    holding=', '.join(t.name for t in robot.carried) or 'nothing', grip='weak' if robot.gentle else 'firm',
                    mic=mic.replace('MIC: ', '').capitalize().replace('Listening - speak now', 'LISTENING'),
                    touch={side: robot.physics.touches(side) for side in arms})

    def show(self, state):
        try:
            self.inbox.put_nowait(state)
        except queue.Full:                       # the window is still busy: skip this frame
            pass

    def close(self):
        if self.alive():
            self.events.put(('quit', ''))
            self.process.join(2)
            if self.process.is_alive():
                self.process.terminate()
