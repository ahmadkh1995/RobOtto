"""Being steered by hand: the sticks set how fast the body should move and turn, moment by moment. The
balance and flight controllers carry it out as they do for every other command."""
import numpy as np

from ..config import ROOM, STAND_Z
from ..maths import wrap
from ..simulation import st
from ..world.navigation import clearance

WALK, SIDEWAYS, TURN = 0.22, 0.16, 0.65          # fastest on foot: ahead and back, to the side (m/s), turning (rad/s)
FLY, FLY_TURN, CLIMB = 0.6, 1.0, 0.35            # fastest in the air
LOWEST, HIGHEST = 1.6, 2.3                       # flying height
BODY, LOADED = 0.2, 0.34                         # room kept from obstacles on foot: empty-handed, carrying
PROTECTED = {'takeoff', 'land', 'height', 'stand_up'}      # the sticks do not break these off half way


class Driving:
    stick, driver, was_moving = None, None, False
    bumps, told = 0, 0.0

    def order(self, action, **info):
        """a button press: do this now, instead of being steered"""
        if self.fell and action != 'stand_up':
            self.tell('I am on the floor. Say stand up.')
            return
        if self.current is not None and self.current_name == 'drive':
            self.current, self.seg = None, None
        self.actions.append((action, info))

    def steer(self, stick):
        """the sticks as they are now (None: let go). Moving one takes over from whatever the robot is doing."""
        moving = stick is not None and stick.moving
        newly, self.was_moving, self.stick = moving and not self.was_moving, moving, stick
        if not moving or self.fell or (self.current is not None and self.current is self.driver):
            return
        busy = self.current is not None and self.current_name != 'drive'
        if (busy or self.actions) and (not newly or self.current_name in PROTECTED):
            return
        if busy and self.current_name != 'settle' and hasattr(self.current, 'close'):
            self.current.close()
        self.actions.clear()
        self.driver = self.drive(first_settle=busy)
        self.current, self.seg, self.current_name, self.info = self.driver, None, 'drive', {}

    def allowed(self, here, there):
        """as far towards 'there' as it may go"""
        if self.air:
            limit = np.maximum(ROOM - 0.75, np.abs(here))
            return np.clip(there, -limit, limit)
        room = LOADED if self.carried else BODY
        now = clearance(here)
        for to in (there, np.array([there[0], here[1]]), np.array([here[0], there[1]])):   # slide along walls
            free = clearance(to)
            if (free >= room or free >= now - 1e-5) and np.linalg.norm(to - here) > 0.3 * np.linalg.norm(there - here):
                return to
        if self.told <= 0:
            self.bumps, self.told = self.bumps + 1, 4.0
            self.tell('Something is in the way.')
        return here

    def drive(self, first_settle=False):
        if first_settle:                                # arms home and at rest before the sticks take over
            yield from self.settle()
        self.back_to = None
        speed, turning = np.zeros(2), [0.0]
        idle, mapped = [0.0], [0.0]

        def done(dt):
            s = self.stick if self.stick is not None and self.stick.moving else None
            air = self.air
            slow = 0.45 if s and s.slow else 1.0
            ahead, side, turn = (s.forward, s.left, s.turn) if s else (0.0, 0.0, 0.0)
            want = np.array([ahead * (FLY if air else WALK), side * (FLY if air else SIDEWAYS)]) * slow
            gain = (1.0 if air else 0.5) * dt           # speed up and slow down gently, or it tips over
            speed[:] += np.clip(want - speed, -gain, gain)
            turning[0] += float(np.clip(turn * (FLY_TURN if air else TURN) * slow - turning[0], -2.5 * dt, 2.5 * dt))

            self.told -= dt
            mapped[0] -= dt
            if mapped[0] <= 0 and self.own is not None and not air:
                mapped[0] = 0.5
                self.own.update(floor=False)

            body, _, facing, _ = self.dynamics.pose()   # where it should be never runs far ahead of where it is
            heading = st['heading'] + turning[0] * dt
            if abs(wrap(heading - facing)) > 0.35 and abs(wrap(heading - facing)) > abs(wrap(st['heading'] - facing)):
                heading = st['heading']
            c, n = np.cos(heading), np.sin(heading)
            here = st['xy'].copy()
            there = here + np.array([[c, -n], [n, c]]) @ speed * dt
            if np.linalg.norm(there - here) > 1e-6:
                there = self.allowed(here, there)
            leash = 0.35 if air else 0.1
            if np.linalg.norm(there - body) > max(leash, np.linalg.norm(here - body)):
                there = here
            height = STAND_Z
            if air:
                height = float(np.clip(st['z'] + (s.climb if s else 0.0) * CLIMB * dt, LOWEST, HIGHEST))
                self.height = height
            neck = st['neck']
            if s and s.centre:
                neck -= np.clip(neck, -2.0 * dt, 2.0 * dt)
            elif s:
                neck = float(np.clip(neck + s.head * 1.2 * dt, -1.4, 1.4))
            st.update(xy=there, heading=heading, z=height, pitch=0.0, neck=neck, nod=0.0,
                      phase='flying' if air else 'walking')

            still = s is None and np.linalg.norm(speed) < 0.01 and abs(turning[0]) < 0.02
            idle[0] = idle[0] + dt if still else 0.0
            return idle[0] > 0.25
        yield None, done
