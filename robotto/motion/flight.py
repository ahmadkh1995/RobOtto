"""Unfolding the drone arms, spinning the propellers, and rising or landing."""
import numpy as np
import mujoco

from ..config import SPIN, STAND_Z
from ..maths import smooth
from ..simulation import m, d, st, LEGQ
from .legs import STAND


def arms_segment(to_open, T=3.5):
    def update(t):
        x = min(t / T, 1)
        st.update(arms=x if to_open else 1 - x, phase='unfolding' if to_open else 'folding')
        if to_open:
            d.qpos[LEGQ] = STAND
    return T, update


def spin_up(T=2.0):
    a0 = st['angle']
    return T, lambda t: st.update(angle=a0 + SPIN * T * min(t / T, 1) ** 2 / 2, spin=min(t / T, 1), phase='spinning up')


def spin_down(T=2.5):
    memo = {}
    def update(t):
        if not memo:                          # stop with the blades back where they fold
            memo['a0'] = st['angle'] - SPIN * t
            memo['a1'] = np.ceil((memo['a0'] + SPIN * T / 2) / np.pi) * np.pi
        x = min(t / T, 1)
        st.update(angle=memo['a0'] + (memo['a1'] - memo['a0']) * (1 - (1 - x) ** 2), spin=1 - x, phase='spinning down')
    return T, update


def vertical(z0, z1, T, label):
    memo = {}
    def update(t):
        if not memo:
            memo['a0'] = st['angle'] - SPIN * t
        x = min(t / T, 1)
        z = z0 + (z1 - z0) * x ** 3 * (10 - 15 * x + 6 * x * x)
        st.update(z=z, angle=memo['a0'] + SPIN * t, spin=1.0, pitch=0.0, phase=label)
        tuck = smooth((z - STAND_Z) / 0.3)    # bend the legs a little in the air
        q = STAND.copy()
        for i in (0, 5):
            q[i + 1] -= 0.25 * tuck; q[i + 2] += 0.5 * tuck; q[i + 3] -= 0.25 * tuck
        d.qpos[LEGQ] = q
    return T, update


def draw_discs(scn):
    """faint blur discs for the spinning propellers"""
    if st['spin'] < 0.05:
        return
    for k in (1, 2, 3, 4):
        for t in ('upper', 'lower'):
            if scn.ngeom >= scn.maxgeom:
                return
            sid = m.site(f'rotor{k}_{t}').id
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([0.19, 0.001, 0.0]),
                                d.site_xpos[sid], d.site_xmat[sid], np.array([0.70, 0.68, 0.56, 0.20 * st['spin']], dtype=np.float32))
            scn.ngeom += 1
