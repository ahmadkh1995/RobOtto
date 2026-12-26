"""The robot: a queue of commands, each carried out as a series of movements."""
import numpy as np
import mujoco

from ..config import STAND_Z, SPIN, FINGER_STRENGTH, WEAK_STRENGTH, WEIGHTS
from ..maths import wrap
from ..motion.arms import arms
from ..motion.flight import spin_down, vertical
from ..physics.dynamics import Dynamics
from ..physics.world import PhysicsWorld
from ..simulation import m, d, st, apply, body_name
from ..voice import commands
from ..world.objects import THINGS
from .driving import Driving
from .flying import Flying
from .hands import Hands
from .walking import Walking


class Robot(Walking, Flying, Hands, Driving):
    def __init__(self):
        st.update(xy=np.array([0.2, -1.55]), heading=np.pi / 2, z=STAND_Z, pitch=0.0, arms=0.0, spin=0.0, neck=0.0, nod=0.0, phase='waiting')
        self.senses, self.own = None, None      # set by Senses: the robot's own map
        self.came_from = {}                     # thing -> where on the map it was picked up
        self.left_at = {}                       # name -> where on the map it was last put down
        self.actions, self.current, self.seg, self.t = [], None, None, 0.0
        self.carried = {}                       # thing -> (arms, offset, rotation)
        self.air, self.back_to, self.clicked, self.me = False, None, None, np.array([0.0, -2.0])
        self.message, self.say, self.look_around = '', [], lambda: []
        self.log, self.info = [], {}            # everything said, and the details of the command being done
        self.last_thing, self.height, self.greeted = None, 1.75, False
        self.dynamics = Dynamics(m)             # the body with mass, motors and balance
        self.arm_bodies = [b for b in range(m.nbody) if body_name(b).startswith('arm:')]
        self.ref, self.fell = None, False       # where the commands want the robot to be
        self.teleport()
        self.physics = PhysicsWorld(THINGS)
        self.gentle = False                     # a deliberately weak grip
        self.lost = {}                          # seconds without any touch, for each held thing

    def pose(self):
        mujoco.mj_kinematics(m, d)
        for a in arms.values():
            a.apply()
        mujoco.mj_kinematics(m, d)

    def pose_after_move(self):
        """bring the body to the new place in st (the test that moves the robot by hand)"""
        self.teleport()

    def teleport(self):
        """stand the physical robot where st says, and draw it there"""
        self.dynamics.reset(st['xy'], st['heading'])
        self.ref = dict(xy=st['xy'].copy(), z=STAND_Z, heading=st['heading'])
        st.update(z=STAND_Z, pitch=0.0)
        apply()
        self.dynamics.show(d)
        self.pose()

    def load(self):
        """what hangs on the torso without joints: the octopus arms and what they hold"""
        out = [(float(m.body_mass[b]), d.xpos[b]) for b in self.arm_bodies]
        for thing, (held, _, _) in self.carried.items():     # carried weight hangs at the hands
            out.append((WEIGHTS[thing.name], np.mean([d.xpos[m.body(f'arm:{a.side}_palm').id] for a in held], axis=0)))
        return out

    def arrive(self, limit=8.0):
        """a movement that ends when the body has reached the reference and come to rest"""
        waited = [0.0]
        def done(dt):
            waited[0] += dt
            r = self.ref
            return waited[0] > limit or (waited[0] > 0.2 and self.dynamics.settled(r['xy'], r['z'], r['heading']))
        return None, done

    def push(self):
        """a shove from the side, to watch the balance work"""
        if not self.fell:
            self.dynamics.push()

    def stand_up(self):
        if not self.fell:
            self.tell('I am already standing.')
        else:
            self.fell, self.air = False, False
            st.update(z=STAND_Z, arms=0.0, spin=0.0, neck=0.0, nod=0.0)
            self.teleport()
            self.tell('I cannot get up by myself yet, so the simulation has set me back on my feet.')
        yield 0.5, lambda t: None

    def notice_fall(self):
        if self.dynamics.fallen and not self.fell:
            self.fell = True
            self.actions.clear()
            if self.current and hasattr(self.current, 'close'):
                self.current.close()
            self.current, self.seg = None, None
            st.update(phase='fallen', neck=0.0, nod=0.0)
            self.tell('I fell over. Say stand up.')

    def feel(self, dt):
        """notice from the fingertip sensors that something has slipped out of a hand"""
        for thing, (held, _, _) in list(self.carried.items()):
            touching = any(self.physics.grasp(a.side, thing) for a in held)
            self.lost[thing] = 0.0 if touching else self.lost.get(thing, 0.0) + dt
            if self.lost[thing] > 0.3:
                del self.carried[thing], self.lost[thing]
                for a in held:
                    a.radius = 0.04
                self.tell(f'I dropped the {thing.name}.')

    def frame(self, held):
        """the moving frame a carried thing is fixed to: one palm, or half way between two"""
        if len(held) == 1:
            k = m.body(f'arm:{held[0].side}_palm').id
            return d.xpos[k].copy(), d.xmat[k].reshape(3, 3).copy()
        p = [d.xpos[m.body(f'arm:{a.side}_palm').id] for a in held]
        h = st['heading']
        return (p[0] + p[1]) / 2, np.array([[np.cos(h), -np.sin(h), 0], [np.sin(h), np.cos(h), 0], [0, 0, 1.0]])

    def tell(self, text):
        self.message = text.upper()
        self.say.append(text)
        self.log.append(text)

    def where(self, thing):
        yield self.watch()
        item = self.own.find(thing, st['xy'])
        if item is None:
            self.tell(f'I have not seen the {thing} yet.')
            return
        v = item['xy'] - st['xy']
        a = np.degrees(wrap(np.arctan2(v[1], v[0]) - st['heading']))
        side = 'in front of me' if abs(a) < 40 else 'behind me' if abs(a) > 140 else 'on my left' if a > 0 else 'on my right'
        self.tell(f'The {thing} is {np.linalg.norm(v):.1f} metres away, {side}.')
        yield from self.look(thing)

    def see(self):
        names = self.look_around()
        self.tell('I can see ' + ', '.join(names) + '.' if names else 'I do not see any objects from here.')
        yield 0.1, lambda t: None

    def grip(self, weak):
        """how hard the finger motors may push; it applies at once to what is in the hands"""
        self.gentle = weak
        for thing, (held, _, _) in self.carried.items():
            for a in held:
                self.physics.set_strength(a.side, WEAK_STRENGTH if weak else FINGER_STRENGTH)
        self.tell('My grip is weak now.' if weak else 'My grip is firm now.')
        yield 0.1, lambda t: None

    def holding(self):
        names = [t.name for t in self.carried]
        felt = sum(self.physics.grasp(a.side, t) for t, (held, _, _) in self.carried.items() for a in held)
        feel = f' I can feel it with {felt} fingertips.' if felt else ''
        self.tell('I am holding the ' + ' and the '.join(names) + '.' + feel if names else 'I am not holding anything.')
        yield 0.1, lambda t: None

    def settle(self):
        """after 'stop', or a command that was broken off: end up in a safe, steady pose"""
        yield from ()
        mujoco.mj_forward(m, d)
        if self.dynamics.mode == 'air' and st['z'] > STAND_Z + 0.02:
            self.air, self.height = True, float(max(st['z'], 1.6))
            yield vertical(st['z'], self.height, 1.5, 'hovering')
        else:
            self.air = False
            if st['spin'] > 0:
                yield spin_down()
            if st['arms'] > 0:
                u0 = st['arms']
                yield 3.0 * u0, lambda t: st.update(arms=u0 * (1 - min(t / (3.0 * u0), 1)), phase='folding')
            st.update(z=STAND_Z, pitch=0.0, nod=0.0)
            yield self.arrive()
        yield from self.carry_pose(self.air, 1.0)
        loose = [a for a in arms.values() if a not in self.busy_arms() and a.u > 0]
        if loose:
            yield from self.arm_home(loose)

    def command(self, text):
        todo = commands.parse(text)
        if not todo:
            self.tell('I did not understand that. Say help to hear what I can do.')
            return
        for action, info in todo:
            if action == 'push':                    # happens at once, whatever else is going on
                self.push()
                continue
            if self.fell and action not in ('stand_up', 'help', 'name', 'hello'):
                self.tell('I am on the floor. Say stand up.')
                return
            if action == 'stop':
                self.actions.clear()
                if self.current and hasattr(self.current, 'close'):
                    self.current.close()
                self.current, self.seg, self.current_name = self.settle(), None, 'settle'
                self.tell('Stopping.')
            elif action == 'name':
                self.tell('My name is RobOtto. You can call me Otto.')
            elif action == 'hello':
                self.tell('Yes? What should I do?')
            elif action == 'help':
                self.tell('Say walk, turn, fly, land, stop, pick up, put down, put on, grip weakly or firmly, bring me, look, push, stand up, or what do you see.')
            else:
                if self.current and self.current_name == 'wander':        # a new order ends the stroll
                    self.current.close()
                    self.current, self.seg = self.settle(), None
                    self.current_name = 'settle'
                self.actions.append((action, info))

    current_name = ''
    def start(self, action, info):
        table = dict(pick=self.pick, put_back=self.put_back, put_down=self.put_down, put_on=self.put_on, bring=self.bring, goto=self.goto, pick_ahead=self.pick_ahead,
                     go=self.go, wander=self.wander, turn=self.turn, takeoff=self.takeoff, land=self.land, height=self.change_height,
                     come=self.come, stand_up=self.stand_up, grip=self.grip, look=self.look, where=self.where, see=self.see, holding=self.holding)
        self.current_name, self.info = action, info
        return table[action](**info)

    def step(self, dt):
        if not self.greeted:
            self.greeted = True
            self.tell('I am RobOtto. What should I do?')
        # the commands work with the reference pose; everyone else sees where the robot really is
        st.update(xy=self.ref['xy'].copy(), z=self.ref['z'], heading=self.ref['heading'], pitch=0.0)
        while self.seg is None:
            if self.current is None:
                if not self.actions:
                    break
                self.current = self.start(*self.actions.pop(0))
            try:
                self.seg, self.t = next(self.current), 0.0
            except StopIteration:
                self.current = None
                if self.dynamics.stepping and not self.air:      # finish the steps before calling it done
                    self.current = iter([self.arrive()])
        if self.seg:
            T, update = self.seg
            if T is None:
                if update(dt):
                    self.seg = None
                elif self.air:
                    st['angle'] += SPIN * dt
            else:
                self.t = min(self.t + dt, T)
                update(self.t)
                if self.t >= T:
                    self.seg = None
        else:
            st['phase'] = 'fallen' if self.fell else 'hovering' if self.air else 'waiting'
            if self.air:                            # keep the propellers turning
                st['angle'] += SPIN * dt
        self.ref = dict(xy=st['xy'].copy(), z=st['z'], heading=st['heading'])
        self.dynamics.step(dt, (st['xy'], st['z'], st['heading']), st['neck'], st['arms'], st['spin'], self.load(), st['nod'])
        xy, z, heading, pitch = self.dynamics.pose()
        st.update(xy=xy, z=z, heading=heading, pitch=pitch)
        apply()
        self.dynamics.show(d)
        self.pose()
        self.physics.step(dt)
        mujoco.mj_forward(m, d)
        self.notice_fall()
        self.feel(dt)
