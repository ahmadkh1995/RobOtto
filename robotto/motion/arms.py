"""The two octopus arms: a bendable chain of discs with a three-finger hand."""
import json
import numpy as np

from ..config import ARMS
from ..maths import smooth, quat_between, matrix, turn
from ..simulation import d, st, place, TORSO

with open(ARMS) as f:
    SHAPE = json.load(f)


class Arm:
    def __init__(self, side):
        a = SHAPE[side]
        self.side, self.sign = side, 1 if side == 'left' else -1
        self.rest = np.vstack([a['nodes'], a['palm']])            # 22 discs and the palm, in the torso's frame
        step = np.linalg.norm(np.diff(self.rest, axis=0), axis=1)
        self.length = step.sum()
        self.along = np.concatenate([[0], np.cumsum(step)]) / self.length
        self.fingers = [{k: np.array(v) for k, v in f.items()} for f in a['fingers']]
        palm = self.rest[-1]
        hand = np.mean([f['tip'] for f in self.fingers], axis=0) - palm
        self.reach_in_hand = np.linalg.norm(hand)
        self.hand = hand / np.linalg.norm(hand)                   # the way the fingers point at rest
        self.down = matrix(quat_between(self.hand, np.array([0, 0, -1.0])))
        for f in self.fingers:                                    # which way round opens each finger
            radial = lambda p: np.linalg.norm(np.cross(p - palm, self.hand))
            f['open1'] = 1 if radial(self.tip(f, 0.2, 0)) > radial(self.tip(f, -0.2, 0)) else -1
            f['open2'] = 1 if radial(self.tip(f, 0, 0.2)) > radial(self.tip(f, 0, -0.2)) else -1
        self.u, self.target, self.radius = 0.0, self.rest[-1].copy(), None
        self.twist = 0.0                                          # wrist turn about the vertical
        self.actual = None                                        # finger angles reached under physics
        self.tuck = False                                         # third finger folded out of the way

    def tip(self, f, a1, a2):
        R1 = turn(f['axis1'], a1)
        pin2 = f['pin1'] + R1 @ (f['pin2'] - f['pin1'])
        return pin2 + R1 @ turn(f['axis2'], a2) @ (f['tip'] - f['pin2'])

    def angles(self, f):
        """finger joint angles that put the tip 'radius' away from the middle of the hand,
        or that far past it when 'radius' is below zero"""
        if self.tuck and f is self.fingers[2]:
            return f['open1'] * 2.4, -f['open2'] * 0.2
        if self.radius is None:
            return 0.0, 0.0
        palm = self.rest[-1]
        out = f['pin1'] - palm
        out = out - self.hand * (out @ self.hand)
        out /= np.linalg.norm(out)
        best = min(np.linspace(-0.7, 1.5, 111), key=lambda x: abs(
            (self.tip(f, f['open1'] * x, -f['open2'] * 0.45 * x) - palm) @ out - self.radius))
        return f['open1'] * best, -f['open2'] * 0.45 * best

    def wrist_turn(self, toward):
        """the twist that points the single third finger along the yaw 'toward' (the other two face it)"""
        R = d.xmat[TORSO].reshape(3, 3) @ self.down              # the hand pointing down, no twist
        v = R @ (self.fingers[2]['pin1'] - self.rest[-1])
        return (toward - np.arctan2(v[1], v[0]) + np.pi) % (2 * np.pi) - np.pi

    def curve(self, end):
        """a smooth bend of the arm's own length from the shoulder to 'end', arriving from above"""
        p0, t0 = self.rest[0], self.rest[1] - self.rest[0]
        t0 = t0 / np.linalg.norm(t0)
        t1 = np.array([0, 0, -1.0])
        u = np.linspace(0, 1, 120)[:, None]
        def bez(k):
            c1, c2 = p0 + k * t0, end - k * t1
            pts = (1-u)**3 * p0 + 3*(1-u)**2*u * c1 + 3*(1-u)*u*u * c2 + u**3 * end
            s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
            return pts, s
        lo, hi = 0.02, 0.9
        for _ in range(18):
            k = (lo + hi) / 2
            lo, hi = (k, hi) if bez(k)[1][-1] < self.length else (lo, k)
        pts, s = bez((lo + hi) / 2)
        return np.stack([np.interp(self.along * s[-1], s, pts[:, i]) for i in range(3)], 1)

    def apply(self):
        u = smooth(self.u)
        nodes = self.rest if u <= 0 else (1 - u) * self.rest + u * self.curve(self.target)
        R, o = d.xmat[TORSO].reshape(3, 3), d.xpos[TORSO]
        for i in range(22):
            q = quat_between(self.rest[i + 1] - self.rest[i], nodes[i + 1] - nodes[i])
            place(f'arm:{self.side}_disc{i}', o + R @ nodes[i], R @ matrix(q))
        aim = (1 - u) * self.hand + u * np.array([0, 0, -1.0])
        Rp = turn((0, 0, 1), u * self.twist) @ R @ matrix(quat_between(self.hand, aim))
        Pp = o + R @ nodes[-1]
        place(f'arm:{self.side}_palm', Pp, Rp)
        for n, f in enumerate(self.fingers, 1):
            a1, a2 = self.actual[n - 1] if self.actual else self.angles(f)
            p1 = Pp + Rp @ (f['pin1'] - self.rest[-1])
            R1 = Rp @ turn(f['axis1'], a1)
            place(f'arm:{self.side}_f{n}l1', p1, R1)
            place(f'arm:{self.side}_f{n}l2', p1 + R1 @ (f['pin2'] - f['pin1']), R1 @ turn(f['axis2'], a2))


arms = {side: Arm(side) for side in ('left', 'right')}


def move(arm, T, target=None, u=None, radius=None, twist=None, label=''):
    """target: a point seen from the torso, or a function giving it afresh at every moment"""
    memo = {}
    def update(t):
        if not memo:
            memo.update(target=arm.target.copy(), u=arm.u, radius=arm.radius, twist=arm.twist)
        x = smooth(t / T)
        if target is not None:
            goal = target() if callable(target) else target
            arm.target = memo['target'] + (goal - memo['target']) * x
        if u is not None:
            arm.u = memo['u'] + (u - memo['u']) * min(t / T, 1)
        if twist is not None:
            arm.twist = memo['twist'] + (twist - memo['twist']) * x
        if radius is not None:
            r0 = memo['radius'] if memo['radius'] is not None else 0.03
            arm.radius = r0 + (radius - r0) * x
        st['phase'] = label
    return T, update


def parallel(*segs):
    T = max(s[0] for s in segs)
    def update(t):
        for Ti, u in segs:
            u(min(t, Ti))
    return T, update
