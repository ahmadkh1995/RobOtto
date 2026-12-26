"""Looks at one thing with the head camera: the network says which pixels show it, the depth camera how far
they are, and fitting the thing's known shape to those points says where it stands and which way it faces.

This works from what the camera delivers. The only other thing used is where the camera sits on the robot
(known from the neck's angle sensors).
"""
import numpy as np
import mujoco

from ..simulation import m
from ..slam.detector import CLASSES, HEIGHT, WIDTH, prepare
from ..slam.geometry import rz, ry
from ..slam.objects import CX, CY, FOCAL, clusters
from .fit import surface, fit

KINDS = {int(getattr(mujoco.mjtGeom, f'mjGEOM_{n.upper()}')): n for n in ('sphere', 'capsule', 'ellipsoid', 'cylinder', 'box')}


class Shape:
    """what the robot knows about a kind of thing beforehand: the surface of its parts, standing upright"""
    def __init__(self, geoms):
        P, N = [], []
        self.parts = []                                  # (place, turn, half size of its box) of each part
        for g in geoms:
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.geom_quat[g])
            R = R.reshape(3, 3)
            self.parts.append((m.geom_pos[g] + R @ m.geom_aabb[g, :3], R, m.geom_aabb[g, 3:].copy()))
            p, n = surface(KINDS[int(m.geom_type[g])], m.geom_size[g])
            P.append(p @ R.T + m.geom_pos[g]); N.append(n @ R.T)
        self.points, self.normals = np.vstack(P), np.vstack(N)
        self.top = float(self.points[:, 2].max())


class Eyes:
    def __init__(self, detector, capture):
        """capture(): (colour picture, readings) as the camera delivers them"""
        self.detector, self.capture, self.shapes = detector, capture, {}

    def points(self, name):
        """the points the camera measures on things of this kind, as seen from the robot: (points, camera)"""
        rgb, camera = self.capture()
        labels, sure = self.detector(prepare(rgb))
        depth = camera['depth'][:HEIGHT, :WIDTH]
        mine = (labels == CLASSES.index(name)) & (sure > 0.6) & (depth > 0.25) & (depth < 2.5)
        inner = mine.copy()                              # not the outline, where the labels bleed
        inner[1:] &= mine[:-1]; inner[:-1] &= mine[1:]; inner[:, 1:] &= mine[:, :-1]; inner[:, :-1] &= mine[:, 1:]
        v, u = np.nonzero(inner)
        z = depth[v, u]
        local = np.stack([(u + 0.5 - CX) / FOCAL * z, -(v + 0.5 - CY) / FOCAL * z, -z], 1)
        level = ry(camera['pitch']).T                    # tilted body -> level body
        return (local @ camera['rotation'].T + camera['position']) @ level, camera['position'] @ level

    def locate(self, name, geoms, pose, near=None):
        """pose: (x, y, z, heading) of the robot, to say where the result is; near: roughly where it should
        be. Returns (position of the thing's base, its turn, misfit), or None if it is not to be seen."""
        cloud, eye = self.points(name)
        if len(cloud) < 25:
            return None
        cloud = cloud @ rz(pose[3]).T + pose[:3]
        eye = eye @ rz(pose[3]).T + pose[:3]
        parts = [cloud[i] for i in clusters(cloud, 0.035) if len(i) >= 25]     # fine, to keep neighbours apart
        if near is not None:                             # the biggest piece close to where it should be
            off = lambda p: np.linalg.norm(np.median(p[:, :2], axis=0) - near)
            parts = sorted((p for p in parts if off(p) < 0.5), key=lambda p: -len(p) / (1 + 6 * off(p)))
        else:
            parts.sort(key=len, reverse=True)
        if not parts:
            return None
        if name not in self.shapes:
            self.shapes[name] = Shape(geoms)
        shape = self.shapes[name]
        return fit(parts[0], (shape.points, shape.normals), eye, shape.top)
