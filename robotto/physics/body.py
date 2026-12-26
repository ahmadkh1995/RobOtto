"""The physical robot: a third MuJoCo model in which the whole body has mass and obeys gravity.

It is built from the same scene file as the picture. The visible shapes are left out, so what remains is
every link with its mass, the joints, the motors with their limits, the feet and other collision shapes,
the walls and the furniture. The legs and the propeller motors get their commands from the balance and
flight controllers. The octopus arms and whatever they hold are not jointed bodies here; together they
are one mass, with its weight and inertia, fixed to the torso where they are.
"""
import xml.etree.ElementTree as ET
import numpy as np
import mujoco

from ..config import SCENE, PHYSICS_DT, HEAD_DOWN

SIDES = ('left', 'right')
LEG = ('hip_yaw', 'hip_roll', 'hip_pitch', 'knee', 'ankle_pitch', 'ankle_roll')
LEG_TORQUE = np.array([15.0, 20.0, 25.0, 30.0, 15.0, 12.0])      # what the leg motors can give, Nm
SOLE = np.array([-0.007, 0.0, -0.0315])                           # middle of the sole, from the ankle roll joint
ROTORS = [f'rotor{k}_{t}' for k in (1, 2, 3, 4) for t in ('upper', 'lower')]
GRAVITY = 9.81
NO_LOAD = 1e-6                                                    # MuJoCo wants a moving body to have some mass
LIFT_RATE = 3.0                                                   # how fast weight is taken over, kg/s
LOAD_SIZE = 0.08                                                  # radius of gyration of the load about its middle


def build_xml():
    root = ET.parse(SCENE).getroot()
    root.remove(root.find('asset'))
    world = root.find('worldbody')
    for body in list(world.findall('body')):
        if body.get('mocap') == 'true' or body.get('name').startswith('arm:'):
            world.remove(body)
    for geom in world.iter('geom'):
        geom.attrib.pop('material', None)

    def strip(element):
        for geom in list(element.findall('geom')):
            if geom.get('class') == 'visual':
                element.remove(geom)
        for child in element.findall('body'):
            strip(child)
    strip(world)
    actuators = root.find('actuator')
    for a in list(actuators):
        if a.get('joint', '').startswith(SIDES):
            actuators.remove(a)
    root.find('option').set('timestep', str(PHYSICS_DT))
    torso = next(b for b in world.iter('body') if b.get('name') == 'torso')
    load = ET.SubElement(torso, 'body', name='load')
    ET.SubElement(load, 'inertial', pos='0 0 0', mass=str(NO_LOAD), diaginertia='1e-6 1e-6 1e-6')
    return ET.tostring(root).decode()


class LegChain:
    """forward and inverse kinematics of one leg, in the torso's frame"""

    def __init__(self, m, side):
        self.side = side
        self.sign = 1 if m.body(f'{side}_hip').pos[1] > 0 else -1        # +1: on the robot's left (+y)
        joints = [m.joint(f'{side}_{j}') for j in LEG]
        self.qadr = np.array([j.qposadr[0] for j in joints])
        self.vadr = np.array([j.dofadr[0] for j in joints])
        self.lo = np.array([j.range[0] for j in joints])
        self.hi = np.array([j.range[1] for j in joints])
        self.axes = [j.axis.copy() for j in joints]
        offsets = []
        for j in joints:                                   # from the joint before to this one
            b = int(j.bodyid[0])
            first = m.body_jntadr[b] == j.id
            offsets.append(m.body_pos[b].copy() if first else np.zeros(3))
        self.offsets = offsets
        self.foot = m.body(f'{side}_foot').id
        self.q = np.array([0.0, 0.0, -0.1, 0.25, -0.15, 0.0])

    def forward(self, q):
        p, R = np.zeros(3), np.eye(3)
        points, axes = [], []
        for off, axis, angle in zip(self.offsets, self.axes, q):
            p = p + R @ off
            a = R @ axis
            points.append(p)
            axes.append(a)
            x, y, z = axis
            c, s = np.cos(angle), np.sin(angle)
            C = 1 - c
            R = R @ np.array([[x * x * C + c, x * y * C - z * s, x * z * C + y * s],
                              [y * x * C + z * s, y * y * C + c, y * z * C - x * s],
                              [z * x * C - y * s, z * y * C + x * s, z * z * C + c]])
        return p + R @ SOLE, R, points, axes

    def solve(self, sole, R_target, iterations=2):
        """joint angles that put the sole at 'sole' with the orientation 'R_target' (both in the torso's frame)"""
        q = self.q
        for _ in range(iterations):
            p, R, points, axes = self.forward(q)
            E = R_target @ R.T
            turn = 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
            J = np.empty((6, 6))
            for i, (o, a) in enumerate(zip(points, axes)):
                r = p - o
                J[0, i], J[1, i], J[2, i] = a[1] * r[2] - a[2] * r[1], a[2] * r[0] - a[0] * r[2], a[0] * r[1] - a[1] * r[0]
                J[3:, i] = a * 0.15
            error = np.concatenate([sole - p, turn * 0.15])
            step = np.linalg.solve(J.T @ J + 4e-6 * np.eye(6), J.T @ error)
            q = np.clip(q + step, self.lo, self.hi)
        self.q = q
        return q


def yaw_matrix(a):
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


class Body:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_string(build_xml())
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.torso = m.body('torso').id
        self.legs = {side: LegChain(m, side) for side in SIDES}
        self.leg_dofs = np.concatenate([self.legs[s].vadr for s in SIDES])
        self.actuator = {m.actuator(i).name: i for i in range(m.nu)}
        self.rotor_ids = [self.actuator[n] for n in ROTORS]
        self.rotor_sites = [m.site(n).id for n in ROTORS]
        self.rotor_drag = np.array([m.actuator(n).gear[5] for n in ROTORS])   # turning moment per newton of thrust
        self.thrust_max = float(m.actuator(ROTORS[0]).ctrlrange[1])
        self.load = m.body('load').id
        self.robot_mass = float(m.body_subtreemass[self.torso]) - NO_LOAD
        self.extra_mass = 0.0                               # arms and what they hold
        self.jac = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        self.jac_com = np.zeros((3, m.nv))
        self.set_neck(0.0)

    @property
    def mass(self):
        return self.robot_mass + self.extra_mass

    # ---- what the controllers read ------------------------------------------------------------------

    def rotation(self):
        return self.d.xmat[self.torso].reshape(3, 3)

    def position(self):
        return self.d.xpos[self.torso]

    def heading(self):
        R = self.rotation()
        return np.arctan2(R[1, 0], R[0, 0])

    def tilt(self):
        return float(np.arccos(np.clip(self.rotation()[2, 2], -1, 1)))

    def observe(self):
        """update positions and velocities; returns the centre of mass, its velocity and the turning rate"""
        m, d = self.m, self.d
        mujoco.mj_step1(m, d)
        mujoco.mj_subtreeVel(m, d)
        R = self.rotation()
        omega = R @ d.qvel[3:6]
        return d.subtree_com[self.torso].copy(), d.subtree_linvel[self.torso].copy(), omega

    # ---- what the controllers command ----------------------------------------------------------------

    def centre_of_mass(self):
        """of the robot and everything hanging on it"""
        return self.d.subtree_com[self.torso]

    def set_leg_torques(self, side, torque):
        leg = self.legs[side]
        self.d.qfrc_applied[leg.vadr] = np.clip(torque, -LEG_TORQUE, LEG_TORQUE)

    def set_thrusts(self, thrusts):
        self.d.ctrl[self.rotor_ids] = thrusts

    def set_neck(self, yaw, nod=0.0):
        self.d.ctrl[self.actuator['neck_yaw']] = yaw
        self.d.ctrl[self.actuator['neck_pitch']] = HEAD_DOWN + nod

    def set_propeller_arms(self, angles):
        for name, angle in angles.items():
            self.d.ctrl[self.actuator[name]] = angle

    def set_load(self, masses, dt=None):
        """masses: (kg, position in the world) of everything that hangs on the torso without joints.
        With dt, a change is taken over gradually, as weight is when something is lifted off its support."""
        total = sum(mass for mass, _ in masses)
        before = self.m.body_mass[self.load]
        gradual = dt is not None and before > NO_LOAD
        if total > 0:
            centre = sum(mass * np.asarray(p, float) for mass, p in masses) / total
            place = self.rotation().T @ (centre - self.position())
            self.m.body_pos[self.load] += (place - self.m.body_pos[self.load]) * (min(dt / 0.15, 1.0) if gradual else 1.0)
        if gradual:
            total = before + float(np.clip(total - before, -LIFT_RATE * dt, LIFT_RATE * dt))
        change = max(total, NO_LOAD) - before
        self.m.body_mass[self.load] += change
        self.m.body_inertia[self.load] = self.m.body_mass[self.load] * LOAD_SIZE ** 2
        for body in (self.load, self.torso, 0):             # the sums MuJoCo keeps for the centre of mass
            self.m.body_subtreemass[body] += change
        self.extra_mass = total

    def advance(self):
        """let one time step pass (after observe and the commands)"""
        d = self.d
        d.xfrc_applied[self.torso, :] = 0
        d.xfrc_applied[self.torso, :3] = self.push_force
        mujoco.mj_step2(self.m, d)

    push_force = np.zeros(3)

    # ---- placing the robot ---------------------------------------------------------------------------

    def place(self, xy, z, heading, feet=None, angles=None):
        """put the robot at rest at a place, legs solved for the given footprints (x, y, yaw)"""
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[:3] = [xy[0], xy[1], z]
        d.qpos[3:7] = [np.cos(heading / 2), 0, 0, np.sin(heading / 2)]
        self.set_neck(0.0)
        d.qpos[m.joint('neck_pitch').qposadr[0]] = HEAD_DOWN
        if angles:
            self.set_propeller_arms(angles)
            for name, angle in angles.items():
                d.qpos[m.joint(name).qposadr[0]] = angle
        R = yaw_matrix(heading)
        for side, leg in self.legs.items():
            if feet:
                x, y, yaw = feet[side]
                leg.q = np.array([0.0, 0.0, -0.1, 0.25, -0.15, 0.0])
                leg.solve(R.T @ (np.array([x, y, 0]) - [xy[0], xy[1], z]), yaw_matrix(yaw - heading), 30)
            d.qpos[leg.qadr] = leg.q
        mujoco.mj_forward(m, d)
