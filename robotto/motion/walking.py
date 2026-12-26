"""Where to be, moment by moment, to walk along a path, turn, or step straight.

Only the body's reference pose is set here; the balance controller places the feet.
"""
import numpy as np

from ..config import SPEED, TURN_SPEED, STAND_Z
from ..maths import smooth, wrap
from ..simulation import st
from ..world.navigation import route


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
    Tturn = abs(turn) / TURN_SPEED + 0.3
    turn2 = 0.0 if face is None else wrap(np.arctan2(*(face - pts[-1])[::-1]) - tangent(L))
    Tturn2 = 0.0 if face is None else abs(turn2) / TURN_SPEED + 0.3
    Twalk = Tturn + L / SPEED
    T = Twalk + Tturn2 + 0.5

    def pose(t):
        if t < Tturn:
            return start, h0 + turn * np.clip((t - 0.2) / max(Tturn - 0.3, 1e-6), 0, 1)
        s = min(SPEED * (t - Tturn), L)
        last = 0.0 if face is None else turn2 * np.clip((t - Twalk) / Tturn2, 0, 1)
        return at(pts, a, s), tangent(s) + last

    def update(t):
        p, h = pose(t)
        env = smooth(min(t, T - t) / 1.2)
        st.update(xy=p, heading=h, z=STAND_Z, pitch=0.0, phase='walking')
        look = wrap(pose(min(t + 0.8, T))[1] - h)
        st['neck'] = np.clip(1.2 * look, -0.8, 0.8) * env
        if t >= T:
            st['neck'] = 0.0
    return T, update
