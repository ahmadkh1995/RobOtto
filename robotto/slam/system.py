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

    def deskew(self, packet, track):
        """the robot moved while the sweep was collected: bring every point to where it is seen from now"""
        end = track[-1]
        out = np.empty_like(packet['points'])
        index = packet['index']
        for k in np.unique(index):
            use = index == k
            level = packet['points'][use] @ ry(packet['odometry'][k][3]).T          # gravity gives roll and pitch
            out[use] = (transform(track[k], level) - end[:3]) @ rz(end[3])
        return out

    def process(self, packet):
        before = self.pose.copy()
        track, grown = self.predict(packet)
        guess = track[-1]
        self.t = packet['t']
        self.var = self.var + grown
        cloud = thin(self.deskew(packet, track), 0.05)
        lidar = ry(packet['odometry'][-1][3]) @ packet['lidar']
        on_floor = packet['odometry'][-1][2] is not None
        self.live = cloud
        duration = sum(r[0] for r in packet['odometry'])

        if not self.keys:                                             # the first sweeps make the first map
            self.pose = guess
            self.pending.append((guess.copy(), cloud))
            if len(self.pending) >= 4:
                self.keyframe(lidar, on_floor)
            return
        if self.status == 'lost':
            self.pose = guess
            self.pending = self.pending[-11:] + [(guess.copy(), cloud)]
            self.waited += 1
            if len(self.pending) >= 8 and self.waited % 2 == 0:        # a wider view tells places apart
                self.relocalise()
            return

        points = select(cloud, self.standing)
        trust = self.var + np.array([0.02, 0.02, 0.015, 0.012]) ** 2
        pose, share, error, H = align(points, self.vmap, guess, trust)
        self.share, self.error = share, error
        if self.status == 'checking':                                 # a place just recognised: does it go on fitting?
            wrong = self.grid.seen_through(transform(pose, points))
            if share < 0.68 or error > self.limit(1.25, 0.04) or wrong > 0.15:
                self.status, self.pose, self.bad = 'lost', guess, 0
                return
            self.pose, self.bad = pose, self.bad + 1
            self.var = np.maximum(np.diag(np.linalg.inv(H + np.diag(1 / trust))), 1e-6)
            if self.bad >= 6:
                self.status, self.bad = 'tracking', 0
            return
        if share < 0.45 or error > self.limit(1.4, 0.05):             # does not fit: trust the odometry, and watch
            self.bad += 1
            self.pose = guess
            self.odometry.velocity = self.odometry.velocity * 0.9     # in the air: do not sail on for ever on an old guess
            if self.bad >= 6:
                self.status = 'lost'
                self.odometry.velocity = np.zeros(3)
            return
        self.bad, self.status = 0, 'tracking'
        self.noise += 0.03 * (min(error, 0.045) - self.noise)
        self.pose = pose
        self.var = np.maximum(np.diag(np.linalg.inv(H + np.diag(1 / trust))), 1e-6)
        if duration > 0 and not on_floor:                              # what the LiDAR had to correct, the velocity had wrong
            self.odometry.velocity = self.odometry.velocity + np.clip(0.5 * (pose[:3] - guess[:3]) / duration, -0.4, 0.4)

        self.pending = self.pending[-7:] + [(pose.copy(), cloud)]
        last = self.keys[-1]
        rel = between(last.pose, pose)
        moved = float(np.linalg.norm(pose[:2] - before[:2]))
        self.travel += moved if moved > 0.002 else 0.0
        if not self.trail or np.linalg.norm((compose(self.keys[self.trail[-1][0]].pose, self.trail[-1][1]))[:2] - pose[:2]) > 0.05:
            self.trail.append((len(self.keys) - 1, rel))
        if not self.dead_trail or np.linalg.norm(self.dead_trail[-1] - self.dead[:2]) > 0.05:
            self.dead_trail.append(self.dead[:2].copy())
        if np.linalg.norm(rel[:2]) > 0.3 or abs(rel[3]) > 0.35 or abs(rel[2]) > 0.3:
            self.keyframe(lidar, on_floor)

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

    def relocalise(self):
        """lost: find where on the floor plan the latest sweeps would fit, then check the best places by
        matching in 3D. A place found this way is only believed after further sweeps fit it too."""
        pose = self.pose
        cloud = thin(np.vstack([(transform(p, c) - pose[:3]) @ rz(pose[3]) for p, c in self.pending]), 0.05)
        points = select(cloud, self.standing, 900)
        tries = []
        for _, x, y, yaw in self.grid.locate(cloud + [0, 0, pose[2]]):
            guess = np.array([x, y, pose[2], yaw])
            found, share, error, H = align(points, self.local_map((x, y)), guess, None, iterations=20, reach=0.4)
            wrong = self.grid.seen_through(transform(found, points))
            tries.append((share - 4 * error - 2 * wrong, share, error, wrong, found))
        if not tries:
            return
        tries.sort(key=lambda t: -t[0])
        score, share, error, wrong, found = tries[0]
        rival = next((t[0] for t in tries[1:] if np.linalg.norm(t[4][:2] - found[:2]) > 0.3 or abs(wrap(t[4][3] - found[3])) > 0.3), -9)
        if share > 0.7 and error < self.limit(1.15, 0.037) and wrong < 0.13 and score - rival > 0.15:
            self.pose = found
            self.var = np.array([0.05, 0.05, 0.03, 0.03]) ** 2
            self.status, self.bad, self.share, self.error = 'checking', 0, share, error
            self.pending = []
            self.vmap = self.local_map(found[:2])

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

    def forget(self, key):
        self.objects.remove(key)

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
