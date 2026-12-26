"""Flight on rotor thrust: eight propellers in four coaxial pairs.

Each step the controller decides which acceleration brings the body to where it should be, tilts the
robot so that the thrust points that way, and shares the needed force and turning moments among the
eight motors, none of which can push more than its limit or pull at all.
"""
import numpy as np
import mujoco

from ..maths import cross
from .body import GRAVITY, ROTORS

MOTOR_LAG = 0.05            # seconds for a propeller to reach the thrust asked of it
MAX_TILT = np.radians(22)


class Flyer:
    def __init__(self, body):
        self.body = body
        self.thrust = np.zeros(len(ROTORS))
        self.inertia, self.age = np.eye(3), 1.0

    def idle(self):
        self.thrust[:] = 0
        self.body.set_thrusts(self.thrust)

    def inertia_about_centre(self, com):
        """how hard the robot, with its limbs as they are, is to turn (in the torso's frame)"""
        body = self.body
        block, unit, column = np.empty((3, 3)), np.zeros(body.m.nv), np.zeros(body.m.nv)
        for i in range(3):                  # the turning part of the mass matrix, limbs locked as they are
            unit[:] = 0
            unit[3 + i] = 1
            mujoco.mj_mulM(body.m, body.d, column, unit)
            block[:, i] = column[3:6]
        r = body.rotation().T @ (com - body.position())
        return block - body.robot_mass * (r @ r * np.eye(3) - np.outer(r, r))

    def mix(self, com, force, moment):
        """motor thrusts that give 'force' along the robot's up axis and 'moment' about its centre"""
        body = self.body
        R = body.rotation()
        B = np.empty((4, len(ROTORS)))
        for i, site in enumerate(body.rotor_sites):
            axis = R.T @ body.d.site_xmat[site].reshape(3, 3)[:, 2]
            arm = R.T @ (body.d.site_xpos[site] - com)
            B[0, i] = axis[2]
            B[1:, i] = cross(arm, axis) + body.rotor_drag[i] * axis
        wrench = np.array([force, *moment])
        weight = np.array([1.0, 4.0, 4.0, 0.6])                   # staying level matters more than the heading
        free = np.ones(len(ROTORS), bool)
        u = np.zeros(len(ROTORS))
        level = force / len(ROTORS)
        for _ in range(3):                                        # motors at a limit stay there; share the rest again
            A = B[:, free] * weight[:, None]
            rest = (wrench - B[:, ~free] @ u[~free]) * weight
            n = int(free.sum())
            if n == 0:
                break
            u[free] = np.linalg.solve(A.T @ A + 0.002 * np.eye(n), A.T @ rest + 0.002 * level)
            over = free & ((u < 0) | (u > body.thrust_max))
            if not over.any():
                break
            u[over] = np.clip(u[over], 0, body.thrust_max)
            free &= ~over
        return np.clip(u, 0, body.thrust_max)

    def control(self, goal, yaw, velocity, rate, at_least=0.0):
        """goal: where the middle of the torso should be, with its speed; yaw and turning rate.
        at_least: keep this part of the weight as thrust even when tilted far over"""
        body = self.body
        dt = body.m.opt.timestep
        com, v, omega = body.observe()
        R = body.rotation()
        self.age += dt
        if self.age > 0.1:
            self.inertia, self.age = self.inertia_about_centre(com), 0.0
        offset = R.T @ (com - body.position())
        heading = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
        wanted = np.asarray(goal, float) + heading @ offset
        a = 7.0 * (wanted - com) + 4.6 * (np.asarray(velocity, float) - v)
        a[:2] *= min(1.0, 3.0 / (np.linalg.norm(a[:2]) + 1e-9))
        a[2] = np.clip(a[2], -4.0, 5.0)
        force = body.mass * (a + [0, 0, GRAVITY])
        up = force / np.linalg.norm(force)
        tilt = np.arccos(np.clip(up[2], -1, 1))
        if tilt > MAX_TILT:
            side = up[:2] / np.linalg.norm(up[:2])
            up = np.array([*(side * np.sin(MAX_TILT)), np.cos(MAX_TILT)])
        # attitude: up axis along the wanted thrust, front towards the wanted heading
        forward = heading[:, 0] - up * (heading[:, 0] @ up)
        forward /= np.linalg.norm(forward)
        target = np.column_stack([forward, cross(up, forward), up])
        E = target @ R.T
        error = 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
        if E.trace() < 1.0:                                       # far off: turn as hard as allowed
            error = error / (np.linalg.norm(error) + 1e-9)
        alpha = 70 * (R.T @ error) - 15 * (R.T @ omega) + R.T @ [0, 0, 3.0 * rate]
        alpha[2] = 16 * (R.T @ error)[2] + 7 * (rate - (R.T @ omega)[2])
        moment = self.inertia @ alpha + cross(R.T @ omega, self.inertia @ (R.T @ omega))
        along = max(force @ R[:, 2], at_least * body.mass * GRAVITY)
        command = self.mix(com, along, moment)
        self.thrust += (command - self.thrust) * min(1.0, dt / MOTOR_LAG)
        body.set_thrusts(self.thrust)

    def hold_up(self, fraction):
        """used while the feet take over after landing: carry this part of the weight, without turning"""
        com, _, _ = self.body.observe()
        dt = self.body.m.opt.timestep
        command = self.mix(com, fraction * self.body.mass * GRAVITY, np.zeros(3))
        self.thrust += (command - self.thrust) * min(1.0, dt / MOTOR_LAG)
        self.body.set_thrusts(self.thrust)
