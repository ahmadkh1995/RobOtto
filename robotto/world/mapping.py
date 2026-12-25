"""The map the robot draws for itself while it moves around.

Floor plan: every LiDAR ray clears the cells it passes over and marks the cell it hits. Objects: the
labelled camera picture and the depth picture give each object's place in the room. Only what has been
within range of a sensor appears. The robot's own position is taken from the simulator (no SLAM).
"""
import numpy as np
import mujoco

from ..config import MAP_CELL, MAP_SPAN, LIDAR_MAP_RANGE, CAMERA_MAP_RANGE, CW, CH
from ..perception.segmentation import GEOM_OBJECT
from ..simulation import m, d, st

N = int(MAP_SPAN / MAP_CELL)
CAMERA = m.camera('realsense').id
STEP = 4                                              # use every 4th pixel of the camera picture


def cells(points):
    return np.clip(((points + MAP_SPAN / 2) / MAP_CELL).astype(int), 0, N - 1)


class Mapper:
    def __init__(self):
        self.reset()

    def reset(self):
        self.seen = np.zeros((N, N), bool)              # [row = y, column = x]
        self.hits = np.zeros((N, N), np.int16)
        self.objects = {}                             # body number -> what is known about it
        self.trail, self.travel = [], 0.0

    def add_lidar(self, origin, points):
        """points: the new LiDAR hits, in the room's coordinates"""
        if not len(points):
            return
        rel = points[:, :2] - origin[:2]
        dist = np.linalg.norm(rel, axis=1)
        keep = (dist < LIDAR_MAP_RANGE) & (np.linalg.norm(points[:, :2] - st['xy'], axis=1) > 0.3)
        points, rel = points[keep], rel[keep]
        for u in np.linspace(0, 0.97, 40):            # the space the rays went through
            c = cells(origin[:2] + rel * u)
            self.seen[c[:, 1], c[:, 0]] = True
        c = cells(points[:, :2])
        self.seen[c[:, 1], c[:, 0]] = True
        solid = c[(points[:, 2] > 0.07) & (points[:, 2] < 1.6)]       # higher than the floor
        np.add.at(self.hits, (solid[:, 1], solid[:, 0]), 1)

    def add_camera(self, depth, seg, carried):
        z = depth[STEP // 2::STEP, STEP // 2::STEP]
        ids = seg[STEP // 2::STEP, STEP // 2::STEP]
        geom = np.where(ids[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), ids[..., 0], -1)
        body = GEOM_OBJECT[geom]
        v, u = np.mgrid[STEP // 2:CH:STEP, STEP // 2:CW:STEP]
        focal = CH / 2 / np.tan(np.radians(m.cam_fovy[CAMERA]) / 2)
        local = np.stack([(u - CW / 2) * z / focal, -(v - CH / 2) * z / focal, -z], axis=-1)
        world = d.cam_xpos[CAMERA] + local @ d.cam_xmat[CAMERA].reshape(3, 3).T
        for b in np.unique(body[body >= 0]):
            mask = (body == b) & (z < CAMERA_MAP_RANGE)
            if mask.sum() < 6 or b in carried:
                continue
            lo, hi = np.percentile(world[mask][:, :2], [2, 98], axis=0)
            self.note(int(b), lo, hi)
        for b in carried:                             # what is in the hands is not part of the room
            self.objects.pop(b, None)

    def note(self, body, lo, hi):
        old = self.objects.get(body)
        movable = m.body_mocapid[body] >= 0
        if old is not None and np.all(lo < old['hi'] + 0.3) and np.all(hi > old['lo'] - 0.3):
            if movable:                               # small things: follow them smoothly
                lo, hi = old['lo'] * 0.7 + lo * 0.3, old['hi'] * 0.7 + hi * 0.3
            else:                                     # furniture: it grows as more sides are seen
                lo, hi = np.minimum(old['lo'], lo), np.maximum(old['hi'], hi)
        name = m.body(body).name.split(':')[1]
        self.objects[body] = dict(name=name, lo=lo, hi=hi, movable=movable)

    def follow(self):
        if not self.trail or np.linalg.norm(st['xy'] - self.trail[-1]) > 0.05:
            if self.trail:
                self.travel += float(np.linalg.norm(st['xy'] - self.trail[-1]))
            self.trail = self.trail[-1500:] + [st['xy'].copy()]

    def snapshot(self):
        """what the control centre draws: the explored part of the grid, the objects and the robot"""
        rows, cols = np.nonzero(self.seen)
        if not len(rows):
            rows = cols = np.array([N // 2])
        r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
        grid = self.seen[r0:r1, c0:c1].astype(np.uint8)
        grid[self.hits[r0:r1, c0:c1] >= 2] = 2
        objects = []
        for body, o in self.objects.items():
            middle, size = (o['lo'] + o['hi']) / 2, o['hi'] - o['lo']
            objects.append(dict(key=body, name=o['name'], x=float(middle[0]), y=float(middle[1]), w=float(size[0]), h=float(size[1]),
                                movable=o['movable'], distance=float(np.linalg.norm(middle - st['xy']))))
        return dict(grid=grid, x0=c0 * MAP_CELL - MAP_SPAN / 2, y0=r0 * MAP_CELL - MAP_SPAN / 2, cell=MAP_CELL,
                    objects=objects, robot=(float(st['xy'][0]), float(st['xy'][1]), float(st['heading'])),
                    trail=[(float(p[0]), float(p[1])) for p in self.trail], area=float(self.seen.sum()) * MAP_CELL ** 2, travel=self.travel)
