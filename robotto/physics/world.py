"""A second, small MuJoCo model in which gravity, friction and motor forces act.

The body of the robot is moved by the animation code. In here, its two hands follow the arms, their
finger joints are driven by motors of limited strength, and the banana is a free body: it stays in a
hand only if the friction of the fingers can carry it.
"""
import numpy as np
import mujoco

from ..config import PHYSICS_DT, BANANA_MASS, BANANA_FRICTION, FINGER_STRENGTH
from ..motion.arms import arms
from ..simulation import m, d, body_name

PHYSICAL = ('banana',)                  # the things that obey physics
SHAPES = {int(getattr(mujoco.mjtGeom, f'mjGEOM_{n.upper()}')): n
          for n in ('plane', 'sphere', 'capsule', 'ellipsoid', 'cylinder', 'box')}


def numbers(v):
    return ' '.join(f'{x:.6g}' for x in np.ravel(v))


def geom_xml(g, pos, quat, extra):
    return (f'<geom type="{SHAPES[int(m.geom_type[g])]}" size="{numbers(m.geom_size[g])}" '
            f'pos="{numbers(pos)}" quat="{numbers(quat)}" {extra}/>')


def room_xml(skip):
    """everything that stands still, copied from the main model"""
    out = []
    for g in range(m.ngeom):
        name = body_name(m.geom_bodyid[g])
        if int(m.geom_type[g]) not in SHAPES or name in skip or not (m.geom_bodyid[g] == 0 or name.startswith('obj:')):
            continue
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, d.geom_xmat[g])
        out.append(geom_xml(g, d.geom_xpos[g], quat, 'contype="1" conaffinity="0" friction="0.9"'))
    return out


def thing_xml(body):
    geoms = np.nonzero(m.geom_bodyid == body)[0]
    mass = BANANA_MASS / len(geoms)
    inner = ''.join(geom_xml(g, m.geom_pos[g], m.geom_quat[g],
                             f'mass="{mass}" contype="1" conaffinity="1" condim="4" friction="{BANANA_FRICTION} 0.02 0.001"')
                    for g in geoms)
    k = m.body_mocapid[body]
    name = body_name(body)
    return f'<body name="{name}" pos="{numbers(d.mocap_pos[k])}" quat="{numbers(d.mocap_quat[k])}"><freejoint name="{name}"/>{inner}</body>'


class PhysicsWorld:
    def __init__(self, things):
        self.things = [t for t in things if t.name in PHYSICAL]
        hands = [hand_xml(a) for a in arms.values()]
        bodies, welds, motors, sensors = (''.join(part) for part in zip(*hands))
        xml = f'''<mujoco>
          <option timestep="{PHYSICS_DT}" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="4"/>
          <worldbody>{''.join(room_xml({t.full for t in self.things}))}{''.join(thing_xml(t.body) for t in self.things)}{bodies}</worldbody>
          <equality>{welds}</equality><actuator>{motors}</actuator><sensor>{sensors}</sensor>
        </mujoco>'''
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.d = mujoco.MjData(self.m)
        self.started = False

    def palm_pose(self, side):
        k = d.model.body_mocapid[m.body(f'arm:{side}_palm').id]
        return d.mocap_pos[k].copy(), d.mocap_quat[k].copy()

    def motor_targets(self):
        for arm in arms.values():
            for n, f in enumerate(arm.fingers, 1):
                for j, angle in zip('ab', arm.angles(f)):
                    self.d.actuator(f'{arm.side}{n}{j}').ctrl = angle

    def step(self, dt):
        """move the hands to where the arms are now, and let time pass"""
        goal = {side: self.palm_pose(side) for side in arms}
        if not self.started:                    # begin with the hands where they belong
            self.started = True
            for side, (pos, quat) in goal.items():
                k = self.m.body_mocapid[self.m.body(f'{side}_target').id]
                self.d.mocap_pos[k], self.d.mocap_quat[k] = pos, quat
                self.d.joint(f'{side}_palm').qpos = [*pos, *quat]
        self.motor_targets()
        ids = {side: self.m.body_mocapid[self.m.body(f'{side}_target').id] for side in arms}
        start = {side: self.d.mocap_pos[k].copy() for side, k in ids.items()}
        steps = max(1, int(round(dt / self.m.opt.timestep)))
        for i in range(1, steps + 1):
            for side, k in ids.items():
                pos, quat = goal[side]
                self.d.mocap_pos[k] = start[side] + (pos - start[side]) * i / steps
                self.d.mocap_quat[k] = quat
            mujoco.mj_step(self.m, self.d)
        self.show()

    def show(self):
        """copy the results back into the picture: finger angles and the pose of the free things"""
        for arm in arms.values():
            arm.actual = [tuple(float(self.d.joint(f'{arm.side}{n}{j}').qpos[0]) for j in 'ab') for n in (1, 2, 3)]
        for t in self.things:
            q = self.d.joint(t.full).qpos
            d.mocap_pos[t.mocap], d.mocap_quat[t.mocap] = q[:3], q[3:]

