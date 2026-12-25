"""Walking along a path, turning, and stepping straight."""
import numpy as np

from ..config import SPEED, CYCLE, SWING, LIFT, SWAY, STAND_Z
from ..maths import smooth, wrap, rot
from ..simulation import st, place_base
from ..world.navigation import route
from .legs import legs, solve_leg


def arc(pts):
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])


def at(pts, a, s):
    return np.array([np.interp(s, a, pts[:, 0]), np.interp(s, a, pts[:, 1])])


def walk_segment(to, face=None, straight=None):
    """walk to a point: round obstacles, or straight along a heading (also backwards)"""
    start, h0 = st['xy'].copy(), st['heading']
    pts = route(start, to) if straight is None else start + (to - start) * np.linspace(0, 1, 40)[:, None]
    a = arc(pts)
    L = a[-1]
    def tangent(s):
        if straight is not None:
            return straight
        v = at(pts, a, min(s + 0.15, L)) - at(pts, a, max(min(s, L - 0.15) - 0.15, 0))
        return np.arctan2(v[1], v[0])
    turn = wrap(tangent(0) - h0)
    if L < 1e-3 and straight is None: turn = 0.0
    Tturn = abs(turn) / 0.7 + 0.3
    turn2 = 0.0 if face is None else wrap(np.arctan2(*(face - pts[-1])[::-1]) - tangent(L))
    Tturn2 = 0.0 if face is None else abs(turn2) / 0.7 + 0.3
    Twalk = Tturn + L / SPEED
    T = Twalk + Tturn2 + 2.2 * CYCLE

    def pose(t):
        if t < Tturn:
            return start, h0 + turn * np.clip((t - 0.2) / max(Tturn - 0.3, 1e-6), 0, 1)
        s = min(SPEED * (t - Tturn), L)
        last = 0.0 if face is None else turn2 * np.clip((t - Twalk) / Tturn2, 0, 1)
        return at(pts, a, s), tangent(s) + last

    def footprint(leg, n):
        p, h = pose(np.clip((n + leg['phase'] + (1 + SWING) / 2) * CYCLE, 0, T))
        return p + rot(h) @ leg['offset']

    def foot(leg, t):
        x = t / CYCLE - leg['phase']
        n = int(np.floor(x)); f = x - n
        if f < SWING:
            u = f / SWING
            a0, a1 = footprint(leg, n - 1), footprint(leg, n)
            lift = LIFT * min(1, np.linalg.norm(a1 - a0) / 0.02)
            return np.array([*(a0 + (a1 - a0) * smooth(u)), leg['height'] + lift * np.sin(np.pi * u)])
        return np.array([*footprint(leg, n), leg['height']])

    def update(t):
        p, h = pose(t)
        env = smooth(min(t, T - t) / 1.2)
        sway = SWAY * env * np.sin(2 * np.pi * (t / CYCLE - SWING / 2 + 0.5))
        st.update(xy=p + rot(h) @ np.array([0.0, -sway]), heading=h, z=STAND_Z, phase='walking')
        look = wrap(pose(min(t + 0.8, T))[1] - h)
        st['neck'] = np.clip(1.2 * look, -0.8, 0.8) * env
        place_base()
        for leg in legs.values():
            solve_leg(leg, foot(leg, t))
        if t >= T:
            st.update(xy=p, neck=0.0)
    return T, update
