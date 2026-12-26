"""Going places on foot, turning and looking."""
import numpy as np

from .. import simulation
from ..config import ROOM, WALK_MARGIN, CARRY_ROOM, HEAD_DOWN
from ..maths import smooth, wrap, heading_vec
from ..motion.walking import walk_segment
from ..simulation import m, d, st
from ..world.navigation import route, clearance, random_pad, cells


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

    # ---------------------------------------------------------------- the robot's own map
    def use(self, senses, own):
        """senses: camera, LiDAR and SLAM; own: the map made from them"""
        self.senses, self.own = senses, own

    def watch(self, seconds=0.4):
        """stand and sense until the map includes what the sensors are reading now"""
        began, waited = self.senses.feed.sensors.t, [0.0]
        def done(dt):
            waited[0] += dt
            latest = self.senses.feed.latest
            ready = latest is not None and latest['t'] >= began + seconds and latest['status'] == 'tracking'
            if ready or waited[0] > seconds + 8.0:
                self.own.update()
                return True
            return False
        return None, done

    def seek(self, name):
        """the thing of this name on the map; if there is none yet, look round for it. None if not found"""
        yield self.watch()
        item = self.own.find(name, st['xy'])
        if item:
            return item
        if name in self.left_at:                # not in view from here, but it knows where it put it
            xy, z = self.left_at[name]
            return dict(name=name, xy=self.own.feed.to_room(xy)[0], z=z, half=np.array([0.1, 0.1]))
        self.tell(f'I have not seen the {name} yet. Looking for it.')
        yield from self.land()
        yield from self.step_back()
        visited = [st['xy'].copy()]
        for place in range(5):
            for _ in range(6):                 # the camera sees about 68 degrees: look all round
                yield self.walk_straight(st['xy'], st['heading'] + np.pi / 3)
                yield self.arrive()
                yield self.watch(1.2)
                item = self.own.find(name, st['xy'])
                if item:
                    return item
            apart = lambda p: min(np.linalg.norm(p - v) for v in visited)       # next, from somewhere quite else
            far = sorted((p for p in cells()[::3] if clearance(p) > 0.5 and apart(p) > 1.2), key=apart, reverse=True)
            spot = next((p for p in far if route(st['xy'], p) is not None), None)
            if place == 4 or spot is None:
                break
            visited.append(spot)
            yield from self.walk_to(spot)
        self.tell(f'I cannot find the {name}.')
        return None

    def nod_to(self, angle, seconds=0.5):
        n0 = st['nod']
        return seconds, lambda t: st.update(nod=n0 + (angle - n0) * smooth(t / seconds), phase='looking')

    def measure(self, name, geoms, xy, z):
        """tip the head towards a thing and measure where it is: (position, turn, misfit) or None"""
        camera = d.cam_xpos[m.camera('realsense').id]
        aim = np.arctan2(camera[2] - (z or 0.0), max(np.linalg.norm(camera[:2] - xy), 0.2))
        aim = float(np.clip(aim - HEAD_DOWN, -0.35, 0.0))    # the neck tips only 12 degrees each way
        v = xy - st['xy']
        yaw = np.clip(wrap(np.arctan2(v[1], v[0]) - st['heading']), -0.7, 0.7)
        n0 = st['neck']
        yield 0.6, lambda t: st.update(neck=n0 + (yaw - n0) * smooth(t / 0.6), phase='looking')
        found = None
        for nod in (aim, aim - 0.12, min(aim + 0.12, 0.0) if aim < 0.0 else -0.22):   # the network is choosy about the view
            yield self.nod_to(nod)
            yield 0.4, lambda t: None
            found = self.senses.locate(name, geoms, xy)
            if found:
                break
        yield self.nod_to(0.0, 0.3)
        st['neck'] = 0.0
        return found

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

    def goal_beside(self, item):
        """the best place to stand next to something on the map, or None"""
        spots = cells()
        if not spots:
            return None
        mid, half = item['xy'], item['half']
        return min(spots, key=lambda c: np.linalg.norm(np.maximum(np.abs(c - mid) - half, 0)) + 0.08 * np.linalg.norm(c - st['xy']))

    def goto(self, thing, air):
        air = self.air if air is None else air
        item = None
        if thing == 'there':
            if self.clicked is None:
                self.tell('Double click on the floor first, then say walk there.')
                return
            target = np.clip(self.clicked, -ROOM + 0.3, ROOM - 0.3)
        else:
            item = yield from self.seek(thing)
            if item is None:
                return
            target = item['xy']
        if air:
            yield from self.takeoff()
            if self.air:
                yield from self.fly_to(target)
            return
        yield from self.land()
        yield from self.step_back()
        yield self.watch()
        if item is None:
            goal = target if clearance(target) >= 0.35 else min(cells(), key=lambda c: np.linalg.norm(c - target), default=None)
            if goal is None:
                self.tell('I do not know the floor there.')
                return
            yield from self.walk_to(goal)
            return
        for again in (False, True):             # the map gets better on the way: look once more on arrival
            item = self.own.find(thing, item['xy']) or item
            goal = self.goal_beside(item)
            if goal is None:
                self.tell(f'I cannot find a way to the {thing}.')
                return
            if again and np.linalg.norm(goal - st['xy']) < 0.25:
                break
            yield from self.walk_to(goal, face=item['xy'])
            yield self.arrive()
            yield self.watch(1.0)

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
                yield self.watch()
                goal = random_pad(WALK_MARGIN)
                if goal is not None and 1.0 < np.linalg.norm(goal - st['xy']) < 3.0 and route(st['xy'], goal) is not None:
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
            yield self.watch()
            spot = min(cells(), key=lambda c: np.linalg.norm(c - target), default=None)
            if spot is None:
                self.tell('I do not know the floor there yet.')
                return
            yield from self.walk_to(spot, face=self.me)

    def look(self, thing=None, way='forward'):
        if thing:
            item = self.own.find(thing, st['xy'])
            if item is None:
                self.tell(f'I have not seen the {thing} yet.')
                return
            v = item['xy'] - st['xy']
            yaw = wrap(np.arctan2(v[1], v[0]) - st['heading'])
        else:
            yaw = dict(left=np.pi / 2, right=-np.pi / 2, back=np.pi, forward=0.0, up=0.0)[way]
        y0 = st['neck']
        yield 1.0, lambda t: st.update(neck=y0 + (yaw - y0) * smooth(t / 1.0), phase='looking')
