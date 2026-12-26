"""Measures SLAM without opening any window: drives the robot round the room and compares the estimate and
the objects on the map with the truth, which SLAM itself never sees.

    python tools/evaluate_slam.py                walking, flying and being picked up and moved
    python tools/evaluate_slam.py --objects      also the object recognition (needs rendering: MUJOCO_GL)
"""
import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import mujoco

from robotto.behaviour.robot import Robot
from robotto.config import CW, CH, STAND_Z
from robotto.perception.lidar import lidar_scan, scan
from robotto.simulation import m, d, st
from robotto.slam.feed import true_pose
from robotto.slam.geometry import wrap, rz
from robotto.slam.sensors import Sensors
from robotto.slam.worker import Core

DT = 1 / 20
TOUR = ['walk to the table', 'turn left', 'turn left', 'walk to the sofa', 'walk to the tv', 'turn right', 'walk to the shelf',
        'walk to the lamp', 'walk to the table', 'turn left', 'go back one metre']
FLIGHT = ['walk to the table', 'fly to the sofa', 'fly to the tv', 'go left one metre', 'land', 'walk to the lamp', 'walk to the table']


class Rig:
    def __init__(self, seed, detector=None):
        self.robot = Robot()
        self.sensors = Sensors(true_pose(), STAND_Z, seed)
        self.core = Core(STAND_Z, detector)
        self.slam = self.core.slam
        self.errors, self.times, self.since_look = [], [], 0.0
        if detector:
            from robotto.perception.camera import camera_capture
            self.capture = camera_capture
            self.colour, self.depth = mujoco.Renderer(m, CH, CW), mujoco.Renderer(m, CH, CW)
            self.depth.enable_depth_rendering()

    def error(self):
        """(position in metres, heading in radians, height in metres)"""
        true, est = self.sensors.truth(true_pose()), self.slam.pose
        return np.linalg.norm(est[:2] - true[:2]), abs(wrap(est[3] - true[3])), abs(est[2] - true[2])

    def step(self):
        self.robot.step(DT)
        lidar_scan(DT)
        packet = self.sensors.tick(DT, true_pose(), scan['new'])
        scan['new'] = []
        if packet:
            began = time.time()
            self.slam.process(packet)
            self.times.append(time.time() - began)
            self.errors.append((*self.error(), np.hypot(*(self.slam.dead[:2] - self.sensors.truth(true_pose())[:2]))))
        self.since_look += DT
        if self.core.detector and self.since_look > 0.3:
            self.since_look = 0.0
            self.core.look(self.sensors.camera(*self.capture(self.colour, self.depth), true_pose()))

    def wait(self, seconds):
        for _ in range(int(seconds / DT)):
            self.step()

    def do(self, command):
        self.robot.command(command)
        for _ in range(int(150 / DT)):
            if not (self.robot.actions or self.robot.current or self.robot.seg):
                break
            self.step()
        self.wait(0.5)

    def carry_off(self, xy, heading):
        """pick the robot up and put it down elsewhere, without its sensors noticing"""
        st.update(xy=np.array(xy, float), heading=heading)
        self.robot.pose_after_move()
        self.sensors.carried_off(true_pose())

    def summary(self):
        e = np.array(self.errors)
        rms = np.sqrt((e[:, :3] ** 2).mean(0))
        return (f'position error rms {rms[0] * 100:.1f} cm (worst {e[:, 0].max() * 100:.1f}), heading {np.degrees(rms[1]):.2f} deg, '
                f'height {rms[2] * 100:.1f} cm | odometry alone ends {e[-1, 3] * 100:.0f} cm out (worst {e[:, 3].max() * 100:.0f}) | '
                f'{len(self.slam.keys)} keyframes, {len(self.slam.loops)} loops | {np.mean(self.times) * 1000:.0f} ms per sweep')


def drive(name, commands, seed, detector=None):
    rig = Rig(seed, detector)
    rig.wait(2)
    for command in commands:
        rig.do(command)
    print(f'{name} (seed {seed}): {rig.summary()}', flush=True)
    return rig


def moved(seed, places):
    rig = Rig(seed)
    rig.wait(2)
    for command in ['walk to the table', 'walk to the sofa', 'walk to the tv', 'walk to the shelf', 'walk to the table']:
        rig.do(command)
    for xy, heading in places:
        rig.carry_off(xy, heading)
        noticed = found = None
        for k in range(150):
            rig.wait(0.1)
            if noticed is None and rig.slam.status != 'tracking':
                noticed = (k + 1) * 0.1
            if noticed is not None and rig.slam.status == 'tracking':
                found = (k + 1) * 0.1
                break
        if found is None:                               # a step or two often helps: more of the room comes into view
            rig.do('turn left')
        position, heading_off, _ = rig.error()
        print(f'moved to ({xy[0]:+.1f}, {xy[1]:+.1f}): noticed after {noticed} s, '
              + (f'found itself after {found:.1f} s' if found else f'after turning it is {rig.slam.status}')
              + f'; now {position * 100:.1f} cm, {np.degrees(heading_off):.1f} deg off', flush=True)


def objects(rig):
    """compares the objects on the map with where they really are"""
    truth = []
    for b in range(m.nbody):
        name = m.body(b).name
        if name.startswith('obj:'):
            p = rz(rig.sensors.turn) @ (d.xpos[b] - rig.sensors.origin)
            truth.append((name.split(':')[1], p[:2]))
    listed = rig.slam.objects.listing(rig.slam.pose, rig.slam.keys)
    used, right, wrong = set(), 0, []
    for item in sorted(listed, key=lambda o: o['name']):
        reach = 0.25 if item['movable'] else 0.6
        near = [(np.hypot(item['x'] - p[0], item['y'] - p[1]), n) for n, (name, p) in enumerate(truth) if name == item['name'] and n not in used]
        if near and min(near)[0] < reach:
            used.add(min(near)[1])
            right += 1
        else:
            wrong.append(f"{item['name']} at ({item['x']:+.1f}, {item['y']:+.1f}) {item['w']:.1f}x{item['h']:.1f} m, hits {next(i['hits'] for i in rig.slam.objects.items if i['key'] == item['key'])}")
    missed = sorted(name for n, (name, _) in enumerate(truth) if n not in used)
    print(f'objects: {len(listed)} on the map, {right} of them correct ({100 * right / max(len(listed), 1):.0f} %); '
          f'{len(used)} of the {len(truth)} in the room found ({100 * len(used) / len(truth):.0f} %)')
    print('  not found: ' + (', '.join(missed) or '-'))
    print('  wrong or double: ' + ('; '.join(wrong) or '-'))


if __name__ == '__main__':
    detector = None
    if '--objects' in sys.argv:
        from robotto.slam.detector import Detector
        detector = Detector()
    rig = drive('walking', TOUR, 1, detector)
    if detector:
        objects(rig)
        import pickle
        pickle.dump((rig.slam.objects, rig.slam.keys, rig.slam.pose), open(os.environ.get('KEEP', os.devnull), 'wb'))
    else:
        drive('walking', TOUR, 2)
        drive('walking and flying', FLIGHT, 3)
        moved(5, [((2.0, -0.2), 3.0), ((-1.8, -1.4), 0.2), ((0.3, 1.2), -1.6), ((0.2, -1.5), 1.5)])
