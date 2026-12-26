"""A second, small MuJoCo model in which gravity, friction and motor forces act.

The robot's body has its own physics model. In here, its two hands follow the arms, their finger
joints are driven by motors of limited strength, and everything the robot can lift is a free body with
its own weight: it stays in a hand only if the friction of the fingers can carry it.
"""
import numpy as np
import mujoco

from ..config import PHYSICS_DT, WEIGHTS, THING_FRICTION, FINGER_STRENGTH
from ..motion.arms import arms
from ..simulation import m, d, body_name
from ..world.objects import GRIP

PHYSICAL = tuple(GRIP)                  # the things that obey physics: all that can be picked up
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


def volume(g):
    a, b, c = m.geom_size[g]
    kind = SHAPES[int(m.geom_type[g])]
    return dict(sphere=4.19 * a**3, capsule=6.28 * a * a * b + 4.19 * a**3, ellipsoid=4.19 * a * b * c,
                cylinder=6.28 * a * a * b, box=8 * a * b * c)[kind]


def thing_xml(thing):
    """a free body with the thing's weight, spread over its parts by their size"""
    geoms = thing.geoms
    share = np.array([volume(g) for g in geoms])
    mass = WEIGHTS[thing.name] * share / share.sum()
    inner = ''.join(geom_xml(g, m.geom_pos[g], m.geom_quat[g],
                             f'mass="{w}" contype="1" conaffinity="1" condim="6" friction="{THING_FRICTION} 0.02 0.002"')
                    for g, w in zip(geoms, mass))
    ellipsoids = [g for g in geoms if SHAPES[int(m.geom_type[g])] == 'ellipsoid']
    if ellipsoids:                              # rounded parts would roll over: give them a flat foot to stand on
        low = min(ellipsoids, key=lambda g: m.geom_pos[g][2] - m.geom_size[g][2])
        rx, ry, rz = m.geom_size[low]
        foot = m.geom_pos[low] + [0, 0, -rz + 0.004]
        inner += (f'<geom type="box" size="{numbers([rx * 0.65, ry * 0.65, 0.004])}" pos="{numbers(foot)}" '
                  f'mass="0.001" contype="1" conaffinity="1" condim="6" friction="{THING_FRICTION} 0.02 0.002"/>')
    pos = d.mocap_pos[thing.mocap].copy()
    pos[2] += max(0.0, thing.pos[2] - thing.box()[0][2])      # a part drawn a little into the floor would be thrown out of it
    return (f'<body name="{thing.full}" pos="{numbers(pos)}" quat="{numbers(d.mocap_quat[thing.mocap])}">'
            f'<freejoint name="{thing.full}"/>{inner}</body>')


def hand_xml(arm):
    """palm and three two-joint fingers, with the same joint places and axes as the visible hand"""
    side, palm = arm.side, arm.rest[-1]
    grip = 'contype="1" conaffinity="0" condim="4" friction="1.2 0.02 0.001"'
    fingers, motors, sensors = '', '', ''
    for n, f in enumerate(arm.fingers, 1):
        link1, link2 = f['pin2'] - f['pin1'], f['tip'] - f['pin2']
        key = f'{side}{n}'
        fingers += f'''<body pos="{numbers(f['pin1'] - palm)}" gravcomp="1">
          <joint name="{key}a" axis="{numbers(f['axis1'])}" damping="0.04" armature="0.0004"/>
          <geom type="capsule" fromto="0 0 0 {numbers(link1)}" size="0.007" mass="0.02" {grip}/>
          <body pos="{numbers(link1)}" gravcomp="1">
            <joint name="{key}b" axis="{numbers(f['axis2'])}" damping="0.03" armature="0.0003"/>
            <geom type="capsule" fromto="0 0 0 {numbers(link2)}" size="0.006" mass="0.012" {grip}/>
            <geom type="sphere" pos="{numbers(link2)}" size="0.009" mass="0.003" {grip}/>
            <site name="{key}tip" type="sphere" pos="{numbers(link2 * 0.8)}" size="0.024" group="4"/>
          </body>
        </body>'''
        for j in 'ab':
            motors += f'<position name="{key}{j}" joint="{key}{j}" kp="6" forcerange="-{FINGER_STRENGTH} {FINGER_STRENGTH}"/>'
        sensors += f'<touch name="{key}" site="{key}tip"/>'
    body = f'''<body name="{side}_target" mocap="true"/>
      <body name="{side}_palm" gravcomp="1"><freejoint name="{side}_palm"/>
        <inertial pos="0 0 0" mass="0.4" diaginertia="0.001 0.001 0.001"/>{fingers}</body>'''
    return body, f'<weld body1="{side}_target" body2="{side}_palm" solref="0.006 1"/>', motors, sensors


class PhysicsWorld:
    def __init__(self, things):
        self.things = [t for t in things if t.name in PHYSICAL and t.mocap >= 0]
        hands = [hand_xml(a) for a in arms.values()]
        bodies, welds, motors, sensors = (''.join(part) for part in zip(*hands))
        xml = f'''<mujoco>
          <option timestep="{PHYSICS_DT}" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="4"/>
          <worldbody>{''.join(room_xml({t.full for t in self.things}))}{''.join(thing_xml(t) for t in self.things)}{bodies}</worldbody>
          <equality>{welds}</equality><actuator>{motors}</actuator><sensor>{sensors}</sensor>
        </mujoco>'''
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.d = mujoco.MjData(self.m)
        self.started = False
        owner = lambda g: self.m.body(self.m.geom_bodyid[g]).name
        self.thing_of = {g: owner(g) for g in range(self.m.ngeom) if owner(g).startswith('obj:')}
        self.finger_of = {}                     # geom -> (side, finger number)
        for side in arms:
            palm = self.m.body(f'{side}_palm').id
            roots = [b for b in range(self.m.nbody) if self.m.body_parentid[b] == palm]
            for n, root in enumerate(roots, 1):
                for g in range(self.m.ngeom):
                    b = self.m.geom_bodyid[g]
                    if b == root or self.m.body_parentid[b] == root:
                        self.finger_of[g] = side, n

    def palm_pose(self, side):
        k = d.model.body_mocapid[m.body(f'arm:{side}_palm').id]
        return d.mocap_pos[k].copy(), d.mocap_quat[k].copy()

    def motor_targets(self):
        for arm in arms.values():
            for n, f in enumerate(arm.fingers, 1):
                for j, angle in zip('ab', arm.angles(f)):
                    self.d.actuator(f'{arm.side}{n}{j}').ctrl = angle

    def set_strength(self, side, torque):
        for n in (1, 2, 3):
            for j in 'ab':
                self.m.actuator(f'{side}{n}{j}').forcerange = [-torque, torque]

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
        turning, turn_from = {}, {side: self.d.mocap_quat[k].copy() for side, k in ids.items()}
        for side in ids:                        # the turn still to make, in the hand's own frame
            turning[side] = np.zeros(3)
            mujoco.mju_subQuat(turning[side], goal[side][1], turn_from[side])
        steps = max(1, int(round(dt / self.m.opt.timestep)))
        for i in range(1, steps + 1):
            for side, k in ids.items():
                self.d.mocap_pos[k] = start[side] + (goal[side][0] - start[side]) * i / steps
                quat = turn_from[side].copy()
                mujoco.mju_quatIntegrate(quat, turning[side], i / steps)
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

    def grasp(self, side, thing):
        """how many of this hand's fingers touch the thing"""
        fingers = set()
        for c in self.d.contact:
            for hand, other in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if self.finger_of.get(hand, ('',))[0] == side and self.thing_of.get(other) == thing.full:
                    fingers.add(self.finger_of[hand][1])
        return len(fingers)

    def touches(self, side):
        """force on each fingertip sensor, in newtons"""
        return [float(self.d.sensor(f'{side}{n}').data[0]) for n in (1, 2, 3)]
