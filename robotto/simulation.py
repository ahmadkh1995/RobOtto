"""The MuJoCo model and the state of the robot, shared by every module."""
import numpy as np
import mujoco

from .config import SCENE, HEAD_DOWN, STAND_Z, FLY
from .maths import smooth


m = mujoco.MjModel.from_xml_path(SCENE)
d = mujoco.MjData(m)
rng = np.random.default_rng()


qadr = lambda name: m.joint(name).qposadr[0]

PROPS = [(qadr(f'prop{k}{t}'), (1 if (k % 2 == 0) == (t == 'u') else -1)) for k in (1, 2, 3, 4) for t in 'ul']

LEG = ('hip_roll', 'hip_pitch', 'knee', 'ankle_pitch', 'ankle_roll')

LEGQ = [qadr(f'{s}_{j}') for s in ('left', 'right') for j in LEG]


st = dict(xy=np.array([0.0, -1.5]), z=STAND_Z, heading=np.pi / 2, pitch=0.0, arms=0.0, spin=0.0, angle=0.0, neck=0.0, phase='waiting')


TORSO = m.body('torso').id


body_name = lambda b: m.body(b).name


ROBOT_GEOM = np.array([m.geom_bodyid[g] > 0 and not body_name(m.geom_bodyid[g]).startswith('obj:') for g in range(m.ngeom)])


def place_base():
    a, p = st['heading'], st['pitch']
    d.qpos[0:2] = st['xy']
    d.qpos[2] = st['z']
    qz = np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)])
    qy = np.array([np.cos(p / 2), 0, np.sin(p / 2), 0])
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, qz, qy)
    d.qpos[3:7] = q


def apply():
    place_base()
    u = st['arms']
    for k in (1, 2, 3, 4):                    # swing out first, then raise
        d.qpos[qadr(f'arm{k}_swivel')] = FLY[f'arm{k}_swivel'] * smooth(u / 0.6)
        d.qpos[qadr(f'arm{k}_fold')] = FLY[f'arm{k}_fold'] * smooth((u - 0.3) / 0.7)
    for adr, way in PROPS:
        d.qpos[adr] = way * st['angle']
    d.qpos[qadr('neck_yaw')] = st['neck']
    d.qpos[qadr('neck_pitch')] = HEAD_DOWN
    mujoco.mj_forward(m, d)


MOCAP = lambda body: m.body_mocapid[body]


def place(name, pos, R):
    """move a free-standing (mocap) body: the arm parts and the things that can be carried"""
    k = MOCAP(m.body(name).id)
    q = np.zeros(4); mujoco.mju_mat2Quat(q, R.ravel())
    d.mocap_pos[k], d.mocap_quat[k] = pos, q
