"""SLAM, put together: each packet of sensor readings moves the estimate on.

odometry -> scan matching against nearby keyframes -> new keyframe now and then -> loop closure and pose
graph -> floor plan and objects. It notices when the scans stop fitting ("lost") and finds itself again.
"""
import numpy as np

from .geometry import rz, ry, wrap, compose, between, transform, thin
from .grid import Grid
from .objects import Landmarks
from .odometry import Odometry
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

