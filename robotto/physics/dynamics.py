"""Moves the physical robot after the pose the commands ask for.

The commands move a reference: where the robot should be, how high, which way it faces. Here the body,
with its mass and motors, follows that reference, on its legs or on its propellers, and the picture is
then drawn from where the body really is.
"""
import numpy as np

from ..config import STAND_Z, FLY, PHYSICS_DT, SHOVE
from ..maths import smooth, wrap
from .balance import Walker
from .body import Body, SIDES, LEG, yaw_matrix
from .flyer import Flyer

TUCK = np.array([0.0, 0.0, -0.25, 0.5, -0.25, 0.0])          # legs bent a little in the air
JOINTS = ([f'{s}_{j}' for s in SIDES for j in LEG] + ['neck_yaw', 'neck_pitch']
          + [f'arm{k}_{j}' for k in (1, 2, 3, 4) for j in ('swivel', 'fold')])


def arm_angles(u):
    """the propeller arms part of the way out: swing first, then raise"""
    return {name: angle * smooth(u / 0.6 if name.endswith('swivel') else (u - 0.3) / 0.7) for name, angle in FLY.items()}


class Dynamics:
    def __init__(self, picture):
        """picture: the MuJoCo model that is drawn"""
        self.body = Body()
        self.walker, self.flyer = Walker(self.body), Flyer(self.body)
        self.from_qpos = np.array([self.body.m.joint(n).qposadr[0] for n in JOINTS])
        self.to_qpos = np.array([picture.joint(n).qposadr[0] for n in JOINTS])
        self.reset(np.zeros(2), 0.0)

    def reset(self, xy, heading):
        """stand at rest at a place (used at the start, and by the test that moves the robot)"""
        self.walker.reset(np.asarray(xy, float), heading)
        self.flyer.idle()
        self.body.push_force = np.zeros(3)
        self.mode, self.lift, self.shove = 'ground', 0.0, None
        self.previous = (np.array([*xy, STAND_Z], float), float(heading))

    # ---- what the robot really does -----------------------------------------------------------------

    @property
    def fallen(self):
        return self.walker.fallen

    @property
    def stepping(self):
        return self.mode != 'ground' or self.walker.walking

    def pose(self):
        """where the body is: xy, height, heading, forward lean"""
        R, p = self.body.rotation(), self.body.position()
        return p[:2].copy(), float(p[2]), float(np.arctan2(R[1, 0], R[0, 0])), float(-np.arcsin(np.clip(R[2, 0], -1, 1)))

    def settled(self, xy, z, heading):
        """has the body arrived at this reference and come to rest?"""
        at, height, facing, _ = self.pose()
        near = np.linalg.norm(at - xy) < 0.03 and abs(height - z) < 0.04 and abs(wrap(facing - heading)) < 0.06
        still = np.linalg.norm(self.body.d.qvel[:3]) < 0.08 and self.body.tilt() < 0.1
        return near and still and (not self.walker.walking if self.mode == 'ground' else self.mode == 'air')

    def show(self, d):
        """copy the body into the drawn model's state"""
        d.qpos[:7] = self.body.d.qpos[:7]
        d.qpos[self.to_qpos] = self.body.d.qpos[self.from_qpos]

    def push(self, direction=None):
        """a sudden shove from the side, to watch the balance work"""
        if direction is None:
            angle = np.random.uniform(0, 2 * np.pi)
            direction = np.array([np.cos(angle), np.sin(angle)])
        self.shove = [0.1, np.array([*direction, 0.0]) * SHOVE / 0.1]

    # ---- time -----------------------------------------------------------------------------------------

    def step(self, dt, reference, neck, arms, spin, load, nod=0.0):
        """reference: (xy, z, heading) asked for now. load: [(kg, place)] of what hangs on the torso."""
        xy, z, heading = reference
        goal = np.array([xy[0], xy[1], z], float)
        before, facing = self.previous
        self.previous = (goal.copy(), float(heading))
        velocity = (goal - before) / max(dt, 1e-6)
        rate = wrap(heading - facing) / max(dt, 1e-6)
        if np.linalg.norm(velocity) > 2.0:              # the reference jumped; that is not a speed
            velocity, rate = np.zeros(3), 0.0
        rate = float(np.clip(rate, -1.5, 1.5))
        body = self.body
        body.set_load(load, dt)
        body.set_neck(neck, nod)
        body.set_propeller_arms(arm_angles(arms))
        if self.mode == 'ground' and not self.fallen and spin > 0.9 and z > STAND_Z + 0.002:
            self.lift_off()
        steps = max(1, int(round(dt / PHYSICS_DT)))
        for i in range(1, steps + 1):
            x = i / steps
            at = before + (goal - before) * x
            yaw = facing + wrap(heading - facing) * x
            if self.shove:
                body.push_force = self.shove[1]
                self.shove[0] -= PHYSICS_DT
                if self.shove[0] <= 0:
                    self.shove = None
            else:
                body.push_force = np.zeros(3)
            if self.mode == 'ground':
                self.walker.control(at[:2], yaw, velocity[:2], rate)
            elif self.mode == 'air':
                self.fly(at, yaw, velocity, rate)
            else:                                        # just landed: the feet take the weight over
                self.lift = max(self.lift - PHYSICS_DT / 0.6, 0.0)
                self.walker.control(at[:2], yaw, velocity[:2], rate, lift=self.lift, hold=True)
                self.flyer.hold_up(self.lift)
                if self.lift <= 0:
                    self.mode = 'ground'
                    self.flyer.idle()
            body.advance()

    def lift_off(self):
        body = self.body
        self.mode, self.landing, self.highest = 'air', 0.0, 0.0
        self.legs_at_liftoff = {s: body.d.qpos[leg.qadr].copy() for s, leg in body.legs.items()}

    def landing_legs(self):
        """the leg angles that put both soles flat under the body's weight, the torso level"""
        body = self.body
        com = body.centre_of_mass()
        lean = float((body.rotation().T @ (com - body.position()))[0])
        out = {}
        for side, leg in body.legs.items():
            leg.q = np.array([0.0, 0.0, -0.1, 0.25, -0.15, 0.0])
            out[side] = leg.solve(np.array([lean, leg.sign * 0.09, -STAND_Z]), yaw_matrix(0.0), 5).copy()
        return out

    def fly(self, goal, yaw, velocity, rate):
        body = self.body
        height = goal[2] - STAND_Z
        self.flyer.control(goal, yaw, velocity, rate)
        self.landing += PHYSICS_DT
        if self.landing > 0.1 or not hasattr(self, 'flat'):
            self.flat, self.landing = self.landing_legs(), 0.0
        tuck = smooth(height / 0.3)
        away = smooth(height / 0.1)                      # leave the floor with the legs as they were
        self.walker.hold_legs({s: self.legs_at_liftoff[s] * (1 - away) + (self.flat[s] + TUCK * tuck) * away
                               for s in SIDES})
        self.highest = max(self.highest, height)
        if self.highest > 0.03 and height < 0.002 and abs(velocity[2]) < 0.05:       # back down after a flight
            if body.position()[2] - STAND_Z < 0.015:
                self.walker.adopt_feet()
                self.mode, self.lift = 'landing', 1.0
