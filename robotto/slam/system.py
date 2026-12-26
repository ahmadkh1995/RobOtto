"""SLAM, put together: each packet of sensor readings moves the estimate on.

odometry -> scan matching against nearby keyframes -> new keyframe now and then -> loop closure and pose
graph -> floor plan and objects. It notices when the scans stop fitting ("lost") and finds itself again.
"""
import numpy as np

from .geometry import rz, ry, wrap, compose, between, transform, thin
from .grid import Grid
from .objects import Landmarks
from .odometry import Odometry
from .places import fingerprint, compare
from .posegraph import PoseGraph
from .registration import align, select
from .voxelmap import VoxelMap
from .sensors import START_YAW


class Keyframe:
    def __init__(self, pose, cloud, lidar, standing, on_floor):
        self.pose, self.cloud, self.lidar, self.on_floor = pose.copy(), cloud, lidar, on_floor
        self.sparse = thin(cloud, 0.08)                   # enough for the floor plan
        self.print = fingerprint(cloud, standing)


class Slam:
    def __init__(self, standing):
        self.standing = standing                  # the robot knows how high its body is when it stands
        self.reset()

    def reset(self):
        self.pose = np.array([0.0, 0.0, self.standing, START_YAW])
        self.var = np.array([1e-6, 1e-6, 1e-6, 1e-6])
        self.odometry, self.reckoning = Odometry(), Odometry()
        self.dead = self.pose.copy()              # odometry alone, kept to show what SLAM corrects
        self.keys, self.graph, self.grid, self.objects = [], PoseGraph(), Grid(), Landmarks()
        self.pending, self.vmap = [], None
        self.status, self.bad, self.waited = 'starting', 0, 0
        self.trail, self.dead_trail, self.loops = [], [], []
        self.travel, self.since_loop, self.t = 0.0, 0, 0.0
        self.share, self.error, self.live = 1.0, 0.0, np.zeros((0, 3))
        self.noise = 0.03                         # how far points usually land from surfaces: learned, sets what counts as a fit

    # ---------------------------------------------------------------- one sweep
    def predict(self, packet):
        """movement only (used for packets that arrive too fast to be matched)"""
        track, grown = self.odometry.predict(self.pose, packet['odometry'], self.standing)
        self.dead = self.reckoning.predict(self.dead, packet['odometry'], self.standing)[0][-1]
        return track, grown

    def skip(self, packet):
        """a sweep there is no time to match: follow the movement it recorded"""
        track, grown = self.predict(packet)
        self.pose, self.var, self.t = track[-1], self.var + grown, packet['t']

    def limit(self, times, at_least):
        """the largest typical distance that still counts as a fit, given how noisy the sensor turns out to be"""
        return max(at_least, times * self.noise)

    # ---------------------------------------------------------------- keyframes, map, loops
    def keyframe(self, lidar, on_floor):
        pose = self.pose.copy()
        cloud = thin(np.vstack([(transform(p, c) - pose[:3]) @ rz(pose[3]) for p, c in self.pending]), 0.04)
        self.pending = []
        key = Keyframe(pose, cloud, lidar, self.standing, on_floor)
        self.keys.append(key)
        i = len(self.keys) - 1
        if i:
            step = between(self.keys[i - 1].pose, pose)
            far = float(np.linalg.norm(step[:2]))
            self.graph.add(i - 1, i, step, 0.015 + 0.03 * far, 0.01 + 0.02 * abs(step[2]), 0.006 + 0.01 * abs(step[3]))
        self.since_loop += 1
        closed = i > 15 and self.since_loop > 3 and self.close_loop(i)
        if not closed:
            self.draw(key)
        self.rebuild_local()
        if self.status == 'starting':
            self.status = 'tracking'

    def draw(self, key):
        self.grid.add(transform(key.pose, key.lidar[None])[0], transform(key.pose, key.sparse))
        key.drawn = key.pose.copy()

    def around(self, j, span=3):
        """the keyframes next to j, merged and written in j's frame"""
        base = self.keys[j].pose
        parts = [(transform(k.pose, k.cloud) - base[:3]) @ rz(base[3]) for k in self.keys[max(j - span, 0):j + span + 1]]
        return VoxelMap(thin(np.vstack(parts), 0.04))

    def rebuild_local(self):
        """the map that scans are matched against"""
        self.vmap = self.local_map(self.pose[:2], newest=6)

    def close_loop(self, i):
        here = self.keys[i]
        reach = 1.2 + 0.03 * self.travel
        near = [j for j in range(i - 12) if np.linalg.norm(self.keys[j].pose[:2] - here.pose[:2]) < reach]
        if not near:
            return False
        ranked = sorted((compare(here.print, self.keys[j].print)[0] + 0.05 * np.linalg.norm(self.keys[j].pose[:2] - here.pose[:2]), j) for j in near)
        points = select(here.cloud, self.standing)
        for _, j in ranked[:2]:
            guess = between(self.keys[j].pose, here.pose)
            step, share, error, H = align(points, self.around(j), guess, np.array([0.3, 0.3, 0.05, 0.15]) ** 2, reach=0.5)
            firm = np.linalg.eigvalsh(H[:2, :2])[0]
            off = between(guess, step)
            if share > 0.72 and error < self.limit(1.07, 0.033) and firm > 2e3 and np.linalg.norm(off[:2]) < reach and abs(off[3]) < 0.5:
                self.graph.add(j, i, step, 0.025, 0.015, 0.008, loop=True)
                self.loops.append((j, i))
                self.since_loop = 0
                old = here.pose.copy()
                poses = np.array([k.pose for k in self.keys])
                self.graph.optimise(poses, {n: self.standing for n, k in enumerate(self.keys) if k.on_floor})
                for k, p in zip(self.keys, poses):
                    k.pose = p
                self.pose = compose(here.pose, between(old, self.pose))
                if np.abs(poses[:-1] - np.array([k.drawn for k in self.keys[:-1]])).max() > 0.03:
                    self.grid = Grid()                            # the floor plan is drawn again from the corrected poses
                    for k in self.keys:
                        self.draw(k)
                else:
                    self.draw(here)
                return True
        return False

    def local_map(self, at, newest=0):
        """the keyframes near a place, whenever they were made, and optionally the most recent ones"""
        far = np.array([np.linalg.norm(k.pose[:2] - at) for k in self.keys])
        near = set(np.argsort(far)[:14].tolist()) | set(range(max(len(self.keys) - newest, 0), len(self.keys)))
        cloud = np.vstack([transform(self.keys[k].pose, self.keys[k].cloud) for k in sorted(near)])
        return VoxelMap(thin(cloud, 0.04))

    # ---------------------------------------------------------------- objects and results
    def see(self, labels, sure, camera, pose=None):
        """pose: where the robot was when the picture was taken"""
        if self.keys and self.status == 'tracking':
            self.objects.observe(labels, sure, camera, self.pose if pose is None else pose, self.keys)

    def snapshot(self):
        grid, x0, y0, area = self.grid.crop()
        trail = [compose(self.keys[k].pose, rel)[:2] for k, rel in self.trail[-1500:]]
        live = thin(transform(self.pose, self.live[self.live[:, 2] + self.standing > 0.06]), 0.08) if len(self.live) else self.live
        poses = [k.pose[:2] for k in self.keys]
        return dict(grid=grid, x0=x0, y0=y0, cell=0.08, area=area, travel=self.travel,
                    objects=self.objects.listing(self.pose, self.keys) if self.keys else [],
                    robot=(float(self.pose[0]), float(self.pose[1]), float(self.pose[3])), height=float(self.pose[2] - self.standing),
                    trail=[(float(p[0]), float(p[1])) for p in trail], reckoning=[(float(p[0]), float(p[1])) for p in self.dead_trail[-1500:]],
                    keyframes=[(float(p[0]), float(p[1])) for p in poses],
                    loops=[((float(poses[j][0]), float(poses[j][1])), (float(poses[i][0]), float(poses[i][1]))) for j, i in self.loops],
                    live=live[:, :2].astype(np.float32), status=self.status, share=float(self.share), t=self.t,
                    sigma=float(np.sqrt(self.var[:2].max())), seen=list(self.objects.seen_now),
                    reckoned=(float(self.dead[0]), float(self.dead[1])))
