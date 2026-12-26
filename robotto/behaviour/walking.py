"""Going places on foot, turning and looking."""
import numpy as np

from .. import simulation
from ..config import ROOM, STEP, WALK_MARGIN, CARRY_ROOM
from ..maths import smooth, wrap, heading_vec
from ..motion.walking import walk_segment
from ..simulation import st
from ..world.navigation import GRID, route, clearance, random_pad
from ..world.objects import find


class Walking:
    def walk_straight(self, to, heading):
        return walk_segment(np.array(to, float), straight=heading)

    def step_back(self):
        """leave the furniture the robot walked up to, before going anywhere"""
        if self.back_to is not None and not self.air:
            to, self.back_to = self.back_to, None
            if self.carried:                    # further, so that what it holds does not hit anything as it turns
                back = heading_vec(st['heading']) * -1
                line = [to + back * b for b in np.arange(0.0, 0.5, 0.05)]
                for i, p in enumerate(line):
                    if clearance(p) < 0.2:
                        break
                    if clearance(p) >= CARRY_ROOM:
                        to = line[i]
                        break
            if np.linalg.norm(to - st['xy']) > 0.05:
                yield self.walk_straight(to, st['heading'])

    def walk_to(self, goal, face=None):
        yield from self.step_back()
        start = st['xy'].copy()
        if np.linalg.norm(goal - start) > 0.08:
            if route(start, goal) is None:
                self.tell('I cannot find a way there.')
                return
            yield walk_segment(goal, face=face)
        elif face is not None:
            v = face - st['xy']
            yield self.walk_straight(st['xy'], np.arctan2(v[1], v[0]))

    def goto(self, thing, air):
        air = self.air if air is None else air
        if thing == 'there':
            if self.clicked is None:
                self.tell('Double click on the floor first, then say walk there.')
                return
            target = np.clip(self.clicked, -ROOM + 0.3, ROOM - 0.3)
            obj = None
        else:
            obj = find(thing)
            if obj is None:
                self.tell(f'I do not know where the {thing} is.')
                return
            target = obj.pos[:2]
        if air:
            yield from self.takeoff()
            if self.air:
                yield from self.fly_to(target)
            return
        yield from self.land()
        yield from self.step_back()
        if obj is None:
            cells = [np.array(c) * STEP for c in GRID]
            goal = target if clearance(target) >= 0.35 else min(cells, key=lambda c: np.linalg.norm(c - target))
            yield from self.walk_to(goal)
        else:
            lo, hi = obj.box()
            mid, half = (lo + hi)[:2] / 2, (hi - lo)[:2] / 2
            cells = [np.array(c) * STEP for c in GRID]
            goal = min(cells, key=lambda c: np.linalg.norm(np.maximum(np.abs(c - mid) - half, 0)) + 0.08 * np.linalg.norm(c - st['xy']))
            yield from self.walk_to(goal, face=target)

    def go(self, way, dist, air):
        air = self.air if air is None else air
        h = st['heading']
        vec = heading_vec(h + dict(forward=0, back=np.pi, left=np.pi / 2, right=-np.pi / 2)[way])
        if air:
            yield from self.takeoff()
            if self.air:
                yield from self.fly_to(st['xy'] + vec * dist, face_travel=False)
            return
        yield from self.land()
        if way == 'back':
            self.back_to = None
        else:
            yield from self.step_back()
        start = st['xy'].copy()
        ok, floor_ = 0.0, min(0.2, clearance(start))
        for s in np.arange(0.05, dist + 0.001, 0.05):
            c = clearance(start + vec * s)
            if c < floor_ - 1e-6:
                break
            ok = s
        if ok < 0.05:
            self.tell('Something is in the way.')
            return
        if ok < dist - 0.1:
            self.tell(f'I can only go {ok:.1f} metres that way.')
        yield self.walk_straight(start + vec * ok, h)

    def wander(self, air):
        air = self.air if air is None else air
        self.tell('Flying around. Say stop when you like.' if air else 'Walking around. Say stop when you like.')
        yield from (self.takeoff() if air else self.land())
        while True:
            if air:
                if not self.air:
                    return
                lim = ROOM - 0.75
                goal = simulation.rng.uniform(-lim, lim)
                if np.linalg.norm(goal - st['xy']) > 1.2:
                    yield from self.fly_to(goal)
            else:
                yield from self.step_back()
                goal = random_pad(WALK_MARGIN)
                if 1.0 < np.linalg.norm(goal - st['xy']) < 3.0 and route(st['xy'], goal) is not None:
                    yield from self.walk_to(goal)

    def turn(self, degrees):
        a = np.radians(degrees)
        if self.air:
            yield self.hover_turn(a)
            return
        yield from self.step_back()
        left = a
        while abs(left) > 1e-3:                     # in steps of at most 150 degrees, so the direction is kept
            part = np.clip(left, -2.6, 2.6); left -= part
            yield self.walk_straight(st['xy'], st['heading'] + part)

    def come(self, air=None):
        air = self.air if air is None else air
        yield from self.step_back()
        lim = ROOM - 0.5
        target = np.clip(self.me, -lim, lim)
        if air:
            yield from self.takeoff()
            if self.air:
                yield from self.fly_to(target)
        else:
            yield from self.land()
            cells = [np.array(c) * STEP for c in GRID]
            yield from self.walk_to(min(cells, key=lambda c: np.linalg.norm(c - target)), face=self.me)

    def look(self, thing=None, way='forward'):
        if thing:
            obj = find(thing)
            if obj is None:
                return
            v = obj.pos[:2] - st['xy']
            yaw = wrap(np.arctan2(v[1], v[0]) - st['heading'])
        else:
            yaw = dict(left=np.pi / 2, right=-np.pi / 2, back=np.pi, forward=0.0, up=0.0)[way]
        y0 = st['neck']
        yield 1.0, lambda t: st.update(neck=y0 + (yaw - y0) * smooth(t / 1.0), phase='looking')
