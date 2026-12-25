"""Picking up, carrying, putting down and bringing things."""
import numpy as np
import mujoco

from ..config import STAND_Z, FINGER_STRENGTH, WEAK_STRENGTH
from ..maths import heading_vec
from ..motion.arms import arms, move, parallel
from ..physics.world import PHYSICAL
from ..simulation import m, d, st, TORSO
from ..world.navigation import route, clearance, surface, rebuild_map
from ..simulation import body_name
from ..world.objects import GRIP, find


class Hands:
    def busy_arms(self):
        return [a for held, _, _ in self.carried.values() for a in held]

    def carry_target(self, arm, held, grip_h, air, sep=0.0):
        if len(held) == 2:
            z = max(0.45, grip_h + 0.37) if air else 0.28
            return np.array([0.38 if air else 0.42, arm.sign * sep, z])
        if air:
            return np.array([0.30, arm.sign * 0.12, min(0.72, max(0.43, grip_h + 0.37))])
        return np.array([0.36, arm.sign * 0.18, max(0.28, grip_h + 0.32)])

    def carry_pose(self, air, T=1.4):
        segs = []
        for thing, (held, offset, R) in self.carried.items():
            sep = abs(held[0].target[1] - held[-1].target[1]) / 2
            for a in held:
                segs.append(move(a, T, target=self.carry_target(a, held, GRIP[thing.name][1], air, sep), u=1.0, label='moving my arms'))
        if segs:
            yield parallel(*segs)

    def spot_near(self, point, facing, support=None):
        """where to stand, and which way to face, to work at 'point' (x, y)"""
        best = None
        for k, ang in enumerate(np.radians([90, -90, 0, 180, 45, 135, -45, -135])):
            f = heading_vec(ang)
            for dist in np.arange(0.34, 0.8, 0.03):
                p = point - f * dist
                if clearance(p) < 0.17:
                    continue
                pre = next((p - f * b for b in np.arange(0.2, 0.8, 0.05) if clearance(p - f * b) >= 0.3), None)
                if pre is None or not facing(p, ang):
                    continue
                if route(st['xy'], pre) is None:
                    continue
                score = (k >= 4) * 1.0 + 0.25 * np.linalg.norm(pre - st['xy']) + abs(dist - 0.52)
                if best is None or score < best[0]:
                    best = (score, p, ang, pre)
        return best

    def to_torso(self, world):
        c, s = np.cos(st['heading']), np.sin(st['heading'])
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        base = np.array([st['xy'][0], st['xy'][1], st['z']])
        mujoco.mj_kinematics(m, d)
        offset = d.xmat[TORSO].reshape(3, 3).T @ (d.xpos[TORSO] - d.qpos[:3])
        return R.T @ (world - base) - offset

    def palm_points(self, held, grip, half, lateral):
        """palm positions (world) to hold something whose grip point is 'grip'"""
        out = []
        for a in held:
            p = grip + (a.sign * half * lateral if len(held) == 2 else 0)
            out.append(p + [0, 0, a.reach_in_hand * 0.9])
        return out

    def reachable(self, held, palms, base, ang):
        c, s = np.cos(ang), np.sin(ang)
        for a, p in zip(held, palms):
            local = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) @ (p - [base[0], base[1], STAND_Z]) + [0.005, 0, -0.015]
            if np.linalg.norm(local - a.rest[0]) > 0.71 or local[0] < 0.22:
                return False
        return True

    def grip_plan(self, thing_name, origin, lo, hi, hands, arm_hint=None):
        """choose arm(s) and a place to stand for something whose base is at 'origin'"""
        need, grip_h, radius = GRIP[thing_name]
        hands = 1 if thing_name in PHYSICAL else max(need, hands)     # the banana needs exactly one hand
        free = [a for a in arms.values() if a not in self.busy_arms()]
        if len(free) < hands:
            return None
        size = hi - lo
        grip = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, origin[2] + grip_h])
        if thing_name in ('laptop', 'cup'):                 # hold these by the body, not the lid or handle
            grip[:2] = origin[:2]
        options = [free] if hands == 2 else [[a] for a in free]
        best = None
        for held in options:
            def facing(p, ang):
                lat = np.array([-np.sin(ang), np.cos(ang), 0])
                half = max(0.055, float(np.abs(lat) @ size) / 2 - 0.005)
                return self.reachable(held, self.palm_points(held, grip, half, lat), p, ang)
            spot = self.spot_near(grip[:2] - (heading_vec(0) * 0), facing)
            if hands == 1 and spot:                          # one hand: put that shoulder behind the thing
                a = held[0]
                left = heading_vec(spot[2] + np.pi / 2)
                shifted = self.spot_near(grip[:2] - left * a.sign * 0.14, facing)
                spot = shifted or spot
            if spot and (best is None or spot[0] < best[0]):
                best = (spot[0], held, spot)
        if best is None:
            return None
        _, held, (_, p, ang, pre) = best
        lat = np.array([-np.sin(ang), np.cos(ang), 0])
        half = max(0.055, float(np.abs(lat) @ size) / 2 - 0.005)
        finger = radius if hands == need else 0.02
        return held, grip, half, lat, finger, p, ang, pre

    def approach(self, plan):
        held, grip, half, lat, finger, p, ang, pre = plan
        yield from self.walk_to(pre)
        yield self.walk_straight(pre, ang)
        yield self.walk_straight(p, ang)
        self.back_to = pre

    def reach(self, held, palms, radius, label, twists=None):
        """both of these are computed now that the robot is standing in place"""
        low = [self.to_torso(p) for p in palms]
        for a, q in zip(held, low):
            if a.u < 0.01:
                a.target = q + [0, 0, 0.13]
        yield parallel(*(move(a, 2.2, target=q + [0, 0, 0.13], u=1.0, radius=radius + 0.035, twist=t, label=label)
                         for a, q, t in zip(held, low, twists or [0.0] * len(held))))
        yield parallel(*(move(a, 1.1, target=q, label=label) for a, q in zip(held, low)))

    def arm_home(self, held):
        yield parallel(*(move(a, 2.0, u=0.0, radius=0.03, twist=0.0, label='arms going home') for a in held))
        for a in held:
            a.radius = None

    def pick(self, things, hands):
        if not things:
            if self.last_thing is None:
                self.tell('Which object should I pick up?')
                return
            things = [self.last_thing]
        for name in things:
            thing = find(name)
            if thing is None or thing.mocap < 0 or thing.name not in GRIP:
                self.tell(f'The {name} is too big or heavy for me to lift.')
                continue
            if thing in self.carried:
                self.tell(f'I already have the {name}.')
                continue
            yield from self.land()
            yield from self.step_back()
            lo, hi = thing.box()
            plan = self.grip_plan(thing.name, thing.pos, lo, hi, hands)
            if plan is None:
                need = max(GRIP[thing.name][0], hands)
                free = 2 - len(set(self.busy_arms()))
                self.tell(f'I need {"both hands" if need == 2 else "a free hand"} for the {name}. Say put it down.' if free < need else f'I cannot reach the {name} from anywhere.')
                continue
            held, grip, half, lat, finger = plan[:5]
            self.tell(f'Picking up the {name}' + (' with both hands.' if len(held) == 2 else '.'))
            yield from self.approach(plan)
            twists = None
            if thing.name in PHYSICAL:              # aim at the middle of it and turn the wrist to suit
                middle = thing.geoms[len(thing.geoms) // 2]
                grip = d.geom_xpos[middle].copy()
                bend = d.geom_xpos[thing.geoms].mean(axis=0) - grip     # the ends curve this way
                twists = [a.wrist_turn(np.arctan2(bend[1], bend[0])) for a in held]
            yield from self.reach(held, self.palm_points(held, grip, half, lat), finger, f'reaching for the {name}', twists)
            if thing.name in PHYSICAL:              # close as far as the motors can, then feel
                torque = WEAK_STRENGTH if self.gentle else FINGER_STRENGTH
                for a in held:
                    self.physics.set_strength(a.side, torque)
                yield parallel(*(move(a, 0.9, radius=0.0, label=f'gripping the {name}') for a in held))
                yield 0.3, lambda t: None
                if sum(f > 0.02 for a in held for f in self.physics.touches(a.side)) < 1:
                    self.tell(f'I do not feel the {name}. I missed it.')
                    yield from self.arm_home(held)
                    continue
            else:
                yield parallel(*(move(a, 0.9, radius=finger + 0.003, label=f'gripping the {name}') for a in held))
            self.pose()
            P, F = self.frame(held)
            self.carried[thing] = (held, F.T @ (thing.pos - P), F.T @ d.xmat[thing.body].reshape(3, 3))
            self.last_thing = name
            rebuild_map(skip=self.carried)
            yield parallel(*(move(a, 1.1, target=a.target + [0, 0, 0.15], label=f'lifting the {name}') for a in held))
            yield from self.step_back()             # clear of the furniture before the arms move again
            yield from self.carry_pose(False)

    def choose_carried(self, names):
        chosen = [t for t in self.carried if not names or t.name in names]
        if not chosen:
            self.tell('I am not holding that.' if self.carried else 'I am not holding anything.')
        return chosen

    def set_down(self, thing, origin, quat, plan_hint=None):
        """the robot is standing in place: lower the thing to 'origin', let go, arms home"""
        if thing not in self.carried:
            return
        held, offset, R = self.carried[thing]
        lo, hi = thing.box()
        grip_h = GRIP[thing.name][1]
        mid = (lo + hi)[:2] / 2 - thing.pos[:2]
        if thing.name in ('laptop', 'cup'):
            mid = mid * 0
        grip = origin + [mid[0], mid[1], grip_h]
        h = st['heading']
        lat = np.array([-np.sin(h), np.cos(h), 0])
        half = abs(held[0].target[1] - held[-1].target[1]) / 2
        palms = [self.to_torso(p) for p in self.palm_points(held, grip, half, lat)]
        yield parallel(*(move(a, 1.6, target=q + [0, 0, 0.13], label=f'putting down the {thing.name}') for a, q in zip(held, palms)))
        yield parallel(*(move(a, 1.1, target=q, label=f'putting down the {thing.name}') for a, q in zip(held, palms)))
        self.carried.pop(thing, None)
        if thing.name not in PHYSICAL:              # physical things just fall into place when let go
            d.mocap_pos[thing.mocap], d.mocap_quat[thing.mocap] = origin, quat
        mujoco.mj_forward(m, d)
        rebuild_map(skip=self.carried)
        radius = GRIP[thing.name][2]
        yield parallel(*(move(a, 0.7, radius=radius + 0.035, label='letting go') for a in held))
        yield parallel(*(move(a, 0.9, target=q + [0, 0, 0.14], label='letting go') for a, q in zip(held, palms)))
        yield from self.arm_home(held)

    def put_back(self, things):
        for thing in self.choose_carried(things):
            yield from self.land()
            yield from self.step_back()
            origin, quat = thing.home
            held = self.carried[thing][0]
            lo, hi = thing.box()
            grip = origin + [0, 0, GRIP[thing.name][1]]
            def facing(p, ang):
                lat = np.array([-np.sin(ang), np.cos(ang), 0])
                half = abs(held[0].target[1] - held[-1].target[1]) / 2
                return self.reachable(held, self.palm_points(held, grip, half, lat), p, ang)
            spot = self.spot_near(origin[:2], facing)
            if spot is None:
                self.tell(f'I cannot reach the place of the {thing.name}.')
                continue
            self.tell(f'Putting the {thing.name} back.')
            yield from self.approach((None, None, None, None, None, spot[1], spot[2], spot[3]))
            if thing in self.carried:
                yield from self.set_down(thing, origin, quat)

    def place_ahead(self, thing, support=None):
        """a free spot just in front of the robot: (x, y, z) or None"""
        h = st['heading']
        held = self.carried[thing][0]
        side = 0 if len(held) == 2 else held[0].sign * 0.14
        for dist in (0.45, 0.5, 0.4, 0.55, 0.36, 0.6):
            for extra in (0, 0.12, -0.12, 0.24, -0.24):
                xy = st['xy'] + heading_vec(h) * dist + heading_vec(h + np.pi / 2) * (side + extra)
                z, body = surface(xy, {thing.body})
                if support is not None and body_name(body).split(':')[:2] != body_name(support).split(':')[:2]:
                    continue
                around = [surface(xy + 0.07 * heading_vec(k * np.pi / 2), {thing.body}) for k in range(4)]
                if all(abs(a[0] - z) < 0.02 for a in around):
                    return np.array([xy[0], xy[1], z])
        return None

    def put_down(self, things):
        for thing in self.choose_carried(things):
            yield from self.land()
            origin = self.place_ahead(thing)
            if origin is None:
                yield from self.step_back()
                origin = self.place_ahead(thing)
            if origin is None:
                self.tell('There is no flat free space in front of me.')
                return
            self.tell(f'Putting down the {thing.name}.')
            yield from self.set_down(thing, origin, thing.home[1])

    def put_on(self, support, things):
        sup = find(support)
        if sup is None:
            self.tell(f'I do not know the {support}.')
            return
        for thing in self.choose_carried(things):
            yield from self.land()
            yield from self.step_back()
            lo, hi = sup.box()
            held = self.carried[thing][0]
            def facing(p, ang):
                xy = p + heading_vec(ang) * 0.46 + heading_vec(ang + np.pi / 2) * (0 if len(held) == 2 else held[0].sign * 0.14)
                z, body = surface(xy, {thing.body})
                if body != sup.body or z > 0.85:
                    return False
                grip = np.array([xy[0], xy[1], z + GRIP[thing.name][1]])
                half = abs(held[0].target[1] - held[-1].target[1]) / 2
                return self.reachable(held, self.palm_points(held, grip, half, np.array([-np.sin(ang), np.cos(ang), 0])), p, ang)
            spot, mid = None, (lo + hi)[:2] / 2
            for point in [mid + np.array([i, j]) * (hi - lo)[:2] * 0.25 for i in (0, -1, 1) for j in (0, -1, 1)]:
                spot = self.spot_near(point, facing)
                if spot:
                    break
            if spot is None:
                self.tell(f'I cannot put anything on the {support}.')
                return
            self.tell(f'Putting the {thing.name} on the {support}.')
            yield from self.approach((None, None, None, None, None, spot[1], spot[2], spot[3]))
            if thing not in self.carried:           # it slipped out on the way
                return
            origin = self.place_ahead(thing, support=sup.body)
            if origin is None:
                self.tell(f'There is no free space on the {support}.')
                return
            yield from self.set_down(thing, origin, thing.home[1])

    def bring(self, things, hands):
        if things:
            yield from self.pick(things, hands)
        if self.carried:
            yield from self.come(air=False)
            self.tell('Here you are.')
