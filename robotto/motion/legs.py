"""Inverse kinematics of the two legs, and the standing pose."""
import numpy as np
import mujoco

from ..config import STAND_Z
from ..maths import rot
from ..simulation import m, d, st, place_base, LEG, LEGQ


d.qpos[:] = m.qpos0
place_base()
mujoco.mj_forward(m, d)
legs = {}
for side, phase in (('left', 0.0), ('right', 0.5)):
    body = m.body(side + '_foot').id
    joints = [m.joint(f'{side}_{j}') for j in LEG]
    st['z'] = 0.506; place_base(); mujoco.mj_forward(m, d)
    legs[side] = dict(body=body, phase=phase, qadr=[j.qposadr[0] for j in joints], vadr=[j.dofadr[0] for j in joints],
                      lo=np.array([j.range[0] for j in joints]), hi=np.array([j.range[1] for j in joints]),
                      offset=rot(-st['heading']) @ (d.xpos[body][:2] - st['xy']), height=d.xpos[body][2])
st['z'] = STAND_Z


def solve_leg(leg, target, iterations=12):
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(iterations):
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        up = d.xmat[leg['body']].reshape(3, 3)[:, 2]
        err = np.concatenate([target - d.xpos[leg['body']], 0.15 * np.cross(up, [0, 0, 1])])
        mujoco.mj_jacBody(m, d, jp, jr, leg['body'])
        J = np.vstack([jp[:, leg['vadr']], 0.15 * jr[:, leg['vadr']]])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), err)
        q = d.qpos[leg['qadr']] + np.clip(dq, -0.2, 0.2)
        d.qpos[leg['qadr']] = np.clip(q, leg['lo'], leg['hi'])

place_base()
for leg in legs.values():
    solve_leg(leg, np.array([*(st['xy'] + leg['offset']), leg['height']]), 60)
STAND = d.qpos[LEGQ].copy()
