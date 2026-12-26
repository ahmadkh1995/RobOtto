"""Taking off, flying, changing height and landing."""
import numpy as np

from ..config import ROOM, PAD_MARGIN, SPIN, STAND_Z
from ..maths import smooth, wrap
from ..motion.flight import arms_segment, spin_up, spin_down, vertical
from ..simulation import st
from ..world.navigation import route, free, cells


class Flying:
    def pad(self, p):
        return free(p, PAD_MARGIN)

    def nearest_pad(self, p):
        near = sorted(cells(), key=lambda c: np.linalg.norm(c - p))
        return next((c for c in near if self.pad(c)), None)

    def takeoff(self):
        if self.air:
            return
        yield from self.step_back()
        yield self.watch()
        if not self.pad(st['xy']):
            pad = self.nearest_pad(st['xy'])
            if pad is None or route(st['xy'], pad) is None:
                self.tell('There is not enough room to open my propellers.')
                return
            self.tell('Walking to open space first.')
            yield from self.walk_to(pad)
        yield self.arrive()                     # stand still before the arms open
        yield from self.carry_pose(True)
        yield arms_segment(True)
        yield spin_up()
        yield vertical(STAND_Z, self.height, 3.5, 'taking off')
        self.air = True

    def fly_to(self, goal, face_travel=True):
        start = st['xy'].copy()
        lim = ROOM - 0.75
        goal = np.clip(goal, -lim, lim)
        dist = np.linalg.norm(goal - start)
        if dist < 0.05:
            return
        h0 = st['heading']
        v = goal - start
        turn = wrap(np.arctan2(v[1], v[0]) - h0) if face_travel else 0.0
        if abs(turn) > 0.1:
            yield self.hover_turn(turn)
        T = max(1.5, dist / 0.55)
        memo = {}
        def update(t):
            memo.setdefault('a0', st['angle'] - SPIN * t)
            x = smooth(t / T)
            st.update(xy=start + v * x, z=self.height, pitch=0.0,
                      angle=memo['a0'] + SPIN * t, spin=1.0, phase='flying')
        yield T, update

    def hover_turn(self, turn):
        h0, memo = st['heading'], {}
        T = abs(turn) / 0.9 + 0.4
        def update(t):
            memo.setdefault('a0', st['angle'] - SPIN * t)
            st.update(heading=h0 + turn * smooth(t / T), angle=memo['a0'] + SPIN * t, spin=1.0, pitch=0.0, phase='turning')
        return T, update

    def land(self):
        if not self.air:
            return
        yield self.watch()
        if not self.pad(st['xy']):
            pad = self.nearest_pad(st['xy'])
            if pad is not None:
                self.tell('Flying to a clear spot to land.')
                yield from self.fly_to(pad)
        yield self.arrive()
        yield vertical(st['z'], STAND_Z, 4.0, 'landing')
        yield self.arrive()                     # feet down and the weight on them
        self.air = False
        yield spin_down()
        yield arms_segment(False)
        yield from self.carry_pose(False)

    def change_height(self, change):
        if not self.air:
            if change < 0:
                self.tell('I am already on the floor.')
                return
            yield from self.takeoff()
            return
        z = float(np.clip(st['z'] + change, 1.6, 2.3))
        if abs(z - st['z']) < 0.05:
            self.tell('That is as far as I go. Say land to come down.' if change < 0 else 'That is as high as I go.')
            return
        self.height = z
        yield vertical(st['z'], z, 1.8, 'flying')
