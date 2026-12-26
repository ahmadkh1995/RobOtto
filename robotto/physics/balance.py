"""Balance and walking on two legs, computed afresh every time step from how the body really moves.

The robot is treated as a weight on top of a stick (the linear inverted pendulum). What decides
whether it stays up is the capture point, where the weight is heading:  c + velocity * sqrt(height / g).
The controller keeps that point where the step plan wants it by moving the point where the feet push on
the floor. The push is turned into leg motor torques through the Jacobian; the swinging leg follows a
path to its landing spot. Footsteps are planned as the robot goes, towards a pose that the commands
move, and a landing spot is shifted when the body is pushed off its plan.
"""
import numpy as np
import mujoco

from ..config import STAND_Z, STEP_DS, STEP_SS, STEP_LIFT, FOOT_APART
from ..maths import cross, wrap
from .body import SIDES, SOLE, GRAVITY, yaw_matrix

COP_X, COP_Y = 0.048, 0.024                    # how far from the middle of a sole the push can be placed
FRICTION = 0.7
HOLD_P = np.array([60.0, 90.0, 90.0, 90.0, 30.0, 20.0])
HOLD_D = np.array([2.5, 3.0, 3.0, 3.0, 0.8, 0.6])


def turn(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (10 - 15 * x + 6 * x * x)


def start_push(xi_now, p1, xi_end, w, T):
    """where the push must start so that, moving evenly to p1, the plan begins at the capture point the body has now"""
    k, E = 1 / (w * T), np.exp(-w * T)
    return (xi_now - p1 * (k - E - k * E) - xi_end * E) / (1 - k + k * E)


def plan_point(segments, w, t):
    """capture point wanted at time t, given where the push should be: segments of (from, to, duration),
    the push moving evenly from one point to the other. Solved backwards from coming to rest."""
    xi = segments[-1][1]
    before = sum(s[2] for s in segments)
    for p0, p1, T in reversed(segments):
        before -= T
        if T <= 0:
            continue
        v = (p1 - p0) / T
        if t >= before or before <= 1e-9:
            u = min(max(t - before, 0.0), T)
            p = p0 + v * u
            return p + v / w + (xi - p1 - v / w) * np.exp(-w * (T - u)), p
        xi = p0 + v / w + (xi - p1 - v / w) * np.exp(-w * T)
    return xi, segments[0][0]


class Walker:
    K_DCM = 5.0                     # how hard the capture point is brought back to its plan, 1/s
    QUICK_DS, QUICK_SS = 0.05, 0.2  # step timing after a shove
    ADJUST_BAND, ADJUST_TIME = 0.015, 0.2       # landing spot correction: ignored error, look-ahead
    PUSH_X, PUSH_Y = 0.052, 0.105   # capture point this far off means: take a step
    STEP_X, STEP_Y = 0.2, 0.33       # longest recovery step
    UPRIGHT, DAMPING = 110.0, 16.0  # torso attitude

    def __init__(self, body):
        self.body = body
        self.feet = {side: np.zeros(3) for side in SIDES}           # middle of each sole on the floor: x, y, heading
        self.reset(np.zeros(2), 0.0)

    # ---- where the feet belong ------------------------------------------------------------------------

    def nominal(self, side, xy, yaw, offset=None):
        leg = self.body.legs[side]
        lean, aside = (self.lean, self.side) if offset is None else offset
        return np.array([*(xy + turn(yaw) @ [lean, leg.sign * FOOT_APART + aside]), yaw])

    def reset(self, xy, heading):
        """stand at rest at a place"""
        body = self.body
        self.disturbed = 0.0
        self.lean, self.side = -0.045, 0.0                          # where the weight is, seen from the torso
        for side in SIDES:
            self.feet[side] = self.nominal(side, xy, heading)
        body.place(xy, STAND_Z, heading, feet=self.feet)
        com, _, _ = body.observe()
        self.lean = float((body.rotation().T @ (com - body.position()))[0])
        for side in SIDES:
            self.feet[side] = self.nominal(side, xy, heading)
        self.under = {side: (self.lean, self.side) for side in SIDES}   # where the weight was when a foot was put down
        body.place(xy, STAND_Z, heading, feet=self.feet)
        self.stand(com[:2].copy())
        self.fallen, self.lift_off, self.steps_taken = False, 0.0, 0

    def stand(self, point):
        self.step, self.zmp, self.goal = None, point, point.copy()
        self.settle = None

    @property
    def walking(self):
        return self.step is not None or self.settle is not None

    def adopt_feet(self):
        """take the feet as they are now (after landing from the air)"""
        body = self.body
        for side, leg in body.legs.items():
            R = body.d.xmat[leg.foot].reshape(3, 3)
            p = body.d.xpos[leg.foot] + R @ SOLE
            self.feet[side] = np.array([p[0], p[1], np.arctan2(R[1, 0], R[0, 0])])
            self.under[side] = (self.lean, self.side)
        com, _, _ = body.observe()
        self.stand(com[:2].copy())
        self.fallen, self.lift_off = False, 0.0

    # ---- planning the steps ---------------------------------------------------------------------------

    def clip_step(self, side, pose, stance):
        """keep a landing spot where the leg can put the foot without tripping over the other one"""
        sign = self.body.legs[side].sign
        local = turn(-stance[2]) @ (pose[:2] - stance[:2])
        reach = self.STEP_X if self.disturbed > 0 else 0.13
        local[0] = np.clip(local[0], -reach, reach)
        local[1] = sign * np.clip(sign * local[1], 0.14, self.STEP_Y if self.disturbed > 0 else 0.22)
        yaw = stance[2] + sign * np.clip(sign * wrap(pose[2] - stance[2]), -0.12, 0.45)
        return np.array([*(stance[:2] + turn(stance[2]) @ local), yaw])

    def predict(self, goal, t):
        xy, yaw, velocity, rate = goal
        t = min(t, 0.8)
        return xy + velocity * t, yaw + rate * t

    def errors(self, goal):
        """how far each foot is from where the pose asks for it (a shift of the weight alone is no reason to step:
        the soles can push anywhere under themselves, and a real push is caught by the capture point)"""
        out = {}
        for side in SIDES:
            want = self.nominal(side, goal[0], goal[1], self.under[side])
            out[side] = (np.linalg.norm(want[:2] - self.feet[side][:2]), abs(wrap(want[2] - self.feet[side][2])))
        return out

    def moving(self, goal):
        return np.linalg.norm(goal[2]) > 0.03 or abs(goal[3]) > 0.1

    def wants_step(self, goal):
        return self.moving(goal) or any(d > 0.025 or a > 0.07 for d, a in self.errors(goal).values())

    def begin(self, goal, swing, from_zmp, ds, ss, from_rest=None):
        stance = SIDES[1 - SIDES.index(swing)]
        width = np.linalg.norm(self.feet[stance][:2] - from_zmp)
        if self.disturbed <= 0:                 # a wide shift of the weight needs more time
            ds = max(ds, STEP_DS + 2.0 * max(width - 0.19, 0.0))
        self.step = dict(swing=swing, stance=stance, t=0.0, ds=ds, ss=ss, zmp0=from_zmp.copy(), from_rest=from_rest,
                         start=self.feet[swing].copy(), target=None, landed=False)
        self.settle = None

    def first_foot(self, goal, push):
        """which foot to lift first"""
        xy, yaw, velocity, rate = goal
        if push is not None:
            # lift the foot away from where the body is falling, so the other one can push back against it
            side_way = (turn(-yaw) @ push)[1]
            fore = abs((turn(-yaw) @ push)[0])
            if abs(side_way) > 0.4 * fore:
                return next(s for s in SIDES if self.body.legs[s].sign * side_way < 0)
        sideways = (turn(-yaw) @ velocity)[1]
        if abs(sideways) > 0.03:
            return next(s for s in SIDES if self.body.legs[s].sign * sideways > 0)
        if abs(rate) > 0.1:
            return next(s for s in SIDES if self.body.legs[s].sign * rate > 0)
        errors = self.errors(goal)
        return max(SIDES, key=lambda s: errors[s][0] + 0.2 * errors[s][1])

    def plan(self, goal, w, xi_now):
        """the landing spot of the swinging foot, and the path the push on the floor should follow"""
        s = self.step
        period = s['ds'] + s['ss']
        stance = self.feet[s['stance']]
        remaining = max(period - s['t'], 0.0)
        want = self.nominal(s['swing'], *self.predict(goal, remaining + 0.5 * period if self.moving(goal) else 0.0))
        target = self.clip_step(s['swing'], want, stance)

        def segments(target):
            footholds = [stance, target]
            other, last = s['stance'], stance
            for k in (1, 2):
                nominal = self.nominal(other, *self.predict(goal, remaining + (k + 0.5) * STEP_PERIOD if self.moving(goal) else 0.0))
                if not self.moving(goal) and np.linalg.norm(nominal[:2] - last[:2]) < 0.025:
                    break
                footholds.append(self.clip_step(other, nominal, footholds[-1]))
                last = footholds[-2]
                other = SIDES[1 - SIDES.index(other)]
            out = [(s['zmp0'], stance[:2], s['ds']), (stance[:2], stance[:2], s['ss'])]
            for k in range(1, len(footholds) - 1):
                out += [(footholds[k - 1][:2], footholds[k][:2], STEP_DS), (footholds[k][:2], footholds[k][:2], STEP_SS)]
            middle = 0.5 * (footholds[-2][:2] + footholds[-1][:2])
            out.append((footholds[-2][:2], middle, STEP_DS * 2))
            return out

        path = segments(target)
        if s.get('from_rest') is not None:                  # the first step: shift the weight onto the standing foot first
            end = plan_point(path[1:], w, 0.0)[0]
            start = start_push(s['from_rest'], path[0][1], end, w, s['ds'])
            s['zmp0'] = self.inside(SIDES, start)
            s['from_rest'] = None
            path = segments(target)
        xi_ref, zmp = plan_point(path, w, s['t'])
        # pushed off the plan: where will the capture point be at touchdown, and step there
        off = xi_now - xi_ref
        size = np.linalg.norm(off)
        if s['t'] > 0.3 * s['ds'] and size > self.ADJUST_BAND:
            shift = off * (size - self.ADJUST_BAND) / size * np.exp(w * min(max(period - s['t'], 0.0), self.ADJUST_TIME))
            if size > 0.06:
                self.disturbed = 0.6
            target = self.clip_step(s['swing'], np.array([*(target[:2] + shift), target[2]]), stance)
        return target, xi_ref, zmp

    # ---- one time step --------------------------------------------------------------------------------

    def control(self, goal_xy, goal_yaw, velocity, rate, lift=0.0, hold=False):
        """set the leg torques. goal: the pose to be at, and how it is moving. lift: the part of the weight
        the propellers still carry, 0..1 (no steps are taken then). hold: keep both feet where they are."""
        body = self.body
        d, dt = body.d, body.m.opt.timestep
        com, v, omega = body.observe()
        R = body.rotation()
        if self.fallen or body.tilt() > 0.8 or body.position()[2] < 0.3:
            self.fallen = True
            for leg in body.legs.values():
                body.set_leg_torques(leg.side, d.qfrc_bias[leg.vadr] - 1.0 * d.qvel[leg.vadr])
            return
        offset = R.T @ (com - body.position())
        rest = self.step is None and self.settle is None            # the feet go under the weight, also a carried one
        self.lean += (float(offset[0]) - self.lean) * dt / (0.3 if rest else 0.7)
        self.side += (float(np.clip(offset[1], -0.05, 0.05)) - self.side) * dt / (0.3 if rest else 1.5)
        h = max(float(com[2]), 0.25)
        w = np.sqrt(GRAVITY / h)
        xi = com[:2] + v[:2] / w
        goal = (np.asarray(goal_xy, float), goal_yaw, np.asarray(velocity, float), rate)
        self.disturbed = max(self.disturbed - dt, 0.0)
        if hold:
            goal = (body.position()[:2].copy(), body.heading(), np.zeros(2), 0.0)

        yaw_ref = goal_yaw
        swing = None
        if self.step is not None:
            s = self.step
            s['t'] += dt
            target, xi_ref, zmp = self.plan(goal, w, xi)
            if s['target'] is None:
                s['target'] = target
            else:
                change = target - s['target']
                change[2] = wrap(change[2])
                s['target'] = s['target'] + np.clip(change, -1.2 * dt, 1.2 * dt)
            u = (s['t'] - s['ds']) / s['ss']
            yaw0 = self.feet[s['stance']][2] + 0.5 * wrap(s['start'][2] - self.feet[s['stance']][2])
            yaw1 = self.feet[s['stance']][2] + 0.5 * wrap(s['target'][2] - self.feet[s['stance']][2])
            yaw_ref = yaw0 + wrap(yaw1 - yaw0) * ease(s['t'] / (s['ds'] + s['ss']))
            if u > 0:
                swing = s['swing']
                x = ease(u / 0.9)
                pose = s['start'] + np.array([*(s['target'][:2] - s['start'][:2]), wrap(s['target'][2] - s['start'][2])]) * x
                height = STEP_LIFT * np.sin(np.pi * min(u, 1.0)) ** 2 - (0.006 if u > 0.9 else 0.0)
                swing_point, swing_yaw = np.array([pose[0], pose[1], height]), pose[2]
                foot_z = d.xpos[body.legs[swing].foot][2] + SOLE[2]
                touching = u > 0.6 and foot_z < 0.008 and self.disturbed > 0
                if u >= 1.0 or touching:
                    self.land_foot(goal, swing_point)
                    swing = None
        elif self.settle is not None:
            s = self.settle
            s['t'] += dt
            xi_ref, zmp = plan_point([(s['from'], s['to'], STEP_DS * 2)], w, s['t'])
            yaw_ref = 0.5 * wrap(self.feet['left'][2] - self.feet['right'][2]) + self.feet['right'][2]
            if s['t'] >= STEP_DS * 2:
                self.stand(s['to'])
        else:
            middle = 0.5 * (self.feet['left'][:2] + self.feet['right'][:2])
            axis = 0.5 * wrap(self.feet['left'][2] - self.feet['right'][2]) + self.feet['right'][2]
            wanted = goal[0] + turn(goal[1]) @ offset[:2]
            local = turn(-axis) @ (wanted - middle)
            wanted = middle + turn(axis) @ np.clip(local, [-0.03, -0.05], [0.03, 0.05])
            move = wanted - self.goal
            self.goal = self.goal + np.clip(move, -0.15 * dt, 0.15 * dt)
            xi_ref = zmp = self.goal
            yaw_ref = axis
            off = turn(-axis) @ (xi - middle)
            if not hold and lift < 0.2:
                pushed = abs(off[0]) > self.PUSH_X or abs(off[1]) > self.PUSH_Y
                if pushed:
                    push = xi - middle
                    self.disturbed = 1.0
                    self.begin(goal, self.first_foot(goal, push), middle, self.QUICK_DS, self.QUICK_SS)
                elif self.wants_step(goal):
                    self.begin(goal, self.first_foot(goal, None), self.goal, 0.4, STEP_SS, from_rest=xi.copy())

        # ---- how the body should accelerate
        cop_wanted = zmp + (1 + self.K_DCM / w) * (xi - xi_ref)
        stance = [s for s in SIDES if s != swing]
        cop_wanted = self.inside(stance, cop_wanted)
        z_ref = STAND_Z + float(com[2] - body.position()[2])
        a_com = np.array([*(w * w * (com[:2] - cop_wanted)), np.clip(90 * (z_ref - com[2]) - 16 * v[2], -4, 4)])
        a_com[:2] *= min(1.0, FRICTION * GRAVITY / (np.linalg.norm(a_com[:2]) + 1e-9))
        tilt = cross(R[:, 2], [0, 0, 1.0])
        alpha = self.UPRIGHT * tilt - self.DAMPING * omega
        alpha[2] = 45 * wrap(yaw_ref - body.heading()) - 11 * omega[2]
        swing_target = None
        if swing:
            swing_target = self.follow(body.legs[swing], swing_point, swing_yaw)
        self.apply_forces(stance, swing, swing_target, a_com, R.T @ alpha)

    def apply_forces(self, stance, swing, swing_target, a_com, alpha):
        """inverse dynamics: the motor torques and floor forces that give the body these accelerations"""
        body = self.body
        m, d = body.m, body.d
        qdd = np.zeros(m.nv)
        Jcom = body.jac_com
        mujoco.mj_jacSubtreeCom(m, d, Jcom, body.torso)
        jacobians = {}
        A, c = Jcom[:, :6].copy(), np.zeros(3)
        for side in stance:                     # a standing foot stays where it is: the leg follows the body
            leg = body.legs[side]
            J = np.zeros((6, m.nv))
            point = d.xpos[leg.foot] + d.xmat[leg.foot].reshape(3, 3) @ SOLE
            mujoco.mj_jac(m, d, J[:3], J[3:], point, leg.foot)
            Jl = J[:, leg.vadr]
            inverse = np.linalg.solve(Jl.T @ Jl + 1e-6 * np.eye(6), Jl.T)
            follow_base = -inverse @ J[:, :6]
            brake = -inverse @ (15 * (J @ d.qvel))
            A += Jcom[:, leg.vadr] @ follow_base
            c += Jcom[:, leg.vadr] @ brake
            jacobians[side] = (J, point, follow_base, brake)
        if swing:
            leg = body.legs[swing]
            wanted, speed = swing_target
            qdd[leg.vadr] = 1000 * (wanted - d.qpos[leg.qadr]) + 55 * (speed - d.qvel[leg.vadr])
            c += Jcom[:, leg.vadr] @ qdd[leg.vadr]
        linear = np.linalg.solve(A[:, :3], a_com - A[:, 3:] @ alpha - c)
        base = np.concatenate([linear, alpha])
        qdd[:6] = base
        for side, (J, point, follow_base, brake) in jacobians.items():
            qdd[body.legs[side].vadr] = follow_base @ base + brake
        needed = np.zeros(m.nv)
        mujoco.mj_mulM(m, d, needed, qdd)
        needed += d.qfrc_bias - d.qfrc_passive
        needed[:6] -= d.qfrc_actuator[:6]                    # what the propellers are doing already
        # what the floor has to supply: the force and moment on the torso's six free coordinates
        R = body.rotation()
        x = body.position()
        force = needed[:3].copy()
        moment = R @ needed[3:6]
        force[2] = max(force[2], 1.0)
        r = np.array([-(moment[1] + x[2] * force[0]), moment[0] - x[2] * force[1]]) / force[2]
        cop = x[:2] + r
        cop = self.inside(stance, cop)
        r = cop - x[:2]
        twist = moment[2] - (r[0] * force[1] - r[1] * force[0])
        centres = [self.feet[s][:2] for s in stance]
        if len(stance) == 2:
            line = centres[1] - centres[0]
            a = np.clip((cop - centres[0]) @ line / (line @ line + 1e-9), 0.0, 1.0)
            share = [1 - a, a]
        else:
            share = [1.0]
        rest = cop - sum(k * p for k, p in zip(share, centres))
        J3 = body.jac
        for side, k, centre in zip(stance, share, centres):
            leg = body.legs[side]
            yaw = self.feet[side][2]
            point = centre + turn(yaw) @ np.clip(turn(-yaw) @ rest, [-COP_X, -COP_Y], [COP_X, COP_Y])
            mujoco.mj_jac(m, d, J3[0], J3[1], np.array([point[0], point[1], 0.0]), leg.foot)
            torque = (needed[leg.vadr] - J3[0][:, leg.vadr].T @ (force * k)
                      - J3[1][2, leg.vadr] * np.clip(twist * k, -3, 3))
            body.set_leg_torques(side, torque)
            leg.q = d.qpos[leg.qadr].copy()
            leg.q_wanted = None
        if swing:
            leg = body.legs[swing]
            body.set_leg_torques(swing, needed[leg.vadr])

    def hold_legs(self, angles):
        """legs that carry no weight (in the air): go to these joint angles"""
        body = self.body
        d = body.d
        for side, leg in body.legs.items():
            torque = d.qfrc_bias[leg.vadr] + HOLD_P * (angles[side] - d.qpos[leg.qadr]) - HOLD_D * d.qvel[leg.vadr]
            body.set_leg_torques(side, torque)

    def follow(self, leg, point, yaw):
        """the joint angles and speeds that take a free leg's sole to 'point'"""
        body = self.body
        d, dt = body.d, body.m.opt.timestep
        R = body.rotation()
        previous = getattr(leg, 'q_wanted', None)
        if previous is None:
            leg.q = d.qpos[leg.qadr].copy()
        wanted = leg.solve(R.T @ (point - body.position()), R.T @ yaw_matrix(yaw), 1 if previous is not None else 4)
        speed = np.zeros(6) if previous is None else np.clip((wanted - previous) / dt, -6, 6)
        leg.q_wanted = wanted.copy()
        return wanted.copy(), speed

    def inside(self, stance, point):
        """the nearest point to 'point' that the feet in 'stance' can push at"""
        def on_foot(side, p):
            f = self.feet[side]
            return f[:2] + turn(f[2]) @ np.clip(turn(-f[2]) @ (p - f[:2]), [-COP_X, -COP_Y], [COP_X, COP_Y])
        if len(stance) == 1:
            return on_foot(stance[0], point)
        a, b = self.feet[stance[0]][:2], self.feet[stance[1]][:2]
        k = np.clip((point - a) @ (b - a) / ((b - a) @ (b - a) + 1e-9), 0.0, 1.0)
        rest = point - (a + k * (b - a))
        f = self.feet[stance[0 if k < 0.5 else 1]]
        return a + k * (b - a) + turn(f[2]) @ np.clip(turn(-f[2]) @ rest, [-COP_X, -COP_Y], [COP_X, COP_Y])

    def land_foot(self, goal, point):
        s = self.step
        swing, stance = s['swing'], s['stance']
        leg = self.body.legs[swing]
        leg.q_wanted = None
        R = self.body.d.xmat[leg.foot].reshape(3, 3)
        p = self.body.d.xpos[leg.foot] + R @ SOLE
        self.feet[swing] = np.array([p[0], p[1], np.arctan2(R[1, 0], R[0, 0])])
        self.under[swing] = (self.lean, self.side)
        self.steps_taken += 1
        zmp = self.feet[stance][:2].copy()
        if self.wants_step(goal) or self.disturbed > 0.3:
            quick = self.disturbed > 0.3
            self.begin(goal, stance, zmp, self.QUICK_DS if quick else STEP_DS, self.QUICK_SS if quick else STEP_SS)
        else:
            middle = 0.5 * (self.feet['left'][:2] + self.feet['right'][:2])
            self.step, self.settle = None, dict(t=0.0, **{'from': zmp, 'to': middle})
            self.goal = middle.copy()


STEP_PERIOD = STEP_DS + STEP_SS
