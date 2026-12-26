"""The things in the room and how each can be held."""
import numpy as np
import mujoco

from ..simulation import m, d, st, body_name


class Thing:
    def __init__(self, body):
        self.body, self.full = body, body_name(body)
        label = self.full.split(':')[1]
        n = int(self.full.split(':')[2])
        self.name = 'tv' if label.startswith('tv') else label
        self.alias = {('chair', 1): 'red chair', ('chair', 2): 'blue chair'}.get((label, n))
        self.mocap = m.body_mocapid[body]
        self.geoms = np.nonzero(m.geom_bodyid == body)[0]
        if self.mocap >= 0:
            self.home = (d.mocap_pos[self.mocap].copy(), d.mocap_quat[self.mocap].copy())

    @property
    def pos(self):
        return d.xpos[self.body].copy()

    def grip_part(self):
        """the parts the fingers go round: the laptop's base, the bag's handle, otherwise all of it"""
        return self.geoms[GRIP_PART.get(self.name, slice(None))]

    def axes(self):
        """its own two level directions, as they point in the room"""
        x = d.xmat[self.body][[0, 3]]
        x = x / np.linalg.norm(x)
        return np.array([x[0], x[1], 0.0]), np.array([-x[1], x[0], 0.0])

    def width(self, u):
        """how far the gripped part reaches along the level direction u"""
        lo, hi = 1e9, -1e9
        for g in self.grip_part():
            R = d.geom_xmat[g].reshape(3, 3)
            c = (d.geom_xpos[g] + R @ m.geom_aabb[g, :3]) @ u
            h = np.abs(R.T @ u) @ m.geom_aabb[g, 3:]
            lo, hi = min(lo, c - h), max(hi, c + h)
        return hi - lo

    def box(self):
        """the smallest upright box round it, as it stands now: (lowest corner, highest corner)"""
        lo, hi = np.full(3, 1e9), np.full(3, -1e9)
        for g in self.geoms:
            R = d.geom_xmat[g].reshape(3, 3)
            c = d.geom_xpos[g] + R @ m.geom_aabb[g, :3]
            h = np.abs(R) @ m.geom_aabb[g, 3:]
            lo, hi = np.minimum(lo, c - h), np.maximum(hi, c + h)
        return lo, hi


# name -> how to hold it: hands needed, grip height above its base, finger radius
GRIP = dict(banana=(1, 0.024, 0.022), apple=(1, 0.048, 0.043), orange=(1, 0.05, 0.045), cup=(1, 0.078, 0.041), bottle=(1, 0.215, 0.019),
            phone=(1, 0.012, 0.039), shoe=(1, 0.07, 0.046), vase=(1, 0.097, 0.062), clock=(1, 0.085, 0.03), bag=(1, 0.4, 0.045),
            book=(2, 0.022, 0.018), bowl=(2, 0.045, 0.014), laptop=(2, 0.014, 0.014), ball=(2, 0.11, 0.022), pillow=(2, 0.12, 0.022))

GRIP_PART = dict(laptop=slice(0, 1), bag=slice(2, 3))


mujoco.mj_forward(m, d)
THINGS = [Thing(b) for b in range(m.nbody) if body_name(b).startswith('obj:')]


def find(name, near=None):
    hits = [t for t in THINGS if name in (t.name, t.alias)]
    if not hits:
        return None
    near = st['xy'] if near is None else near
    return min(hits, key=lambda t: np.linalg.norm(t.pos[:2] - near))
