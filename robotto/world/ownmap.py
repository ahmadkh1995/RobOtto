"""The robot's own map, as the parts that plan its movements use it: what it has mapped as solid, where it
has seen empty floor, and where the things it recognised are. Nothing here comes from the simulator; the
points are only placed relative to the robot (see Feed.to_room)."""
import numpy as np

from ..config import STEP
from .navigation import set_map

# furniture with parts the LiDAR looks past (a table top, a seat): its whole footprint is kept clear of
HIDDEN = {'table', 'chair', 'sofa', 'shelf', 'tv stand', 'tv', 'stool', 'cabinet'}
BLED = 0.1              # recognised outlines come out this much too big; the LiDAR's cells give the true edge
STOOD = 0.35            # the floor this close to where the robot has been is empty: it stood there


class OwnMap:
    def __init__(self, feed):
        self.feed, self.stamp = feed, None

    def update(self, floor=True):
        """takes in the newest map. floor=False: only what is solid, quickly, for being steered by hand"""
        data = self.feed.latest
        if data is None or self.feed.anchor is None or (floor and (data['t'], data['robot']) == self.stamp):
            return
        self.stamp = (data['t'], data['robot']) if floor else None
        grid, cell = data['grid'], data['cell']
        origin = np.array([data['x0'], data['y0']])
        grid = np.pad(grid, 8)
        origin = origin - 8 * cell
        rows, cols = grid.shape
        x = origin[0] + (np.arange(cols) + 0.5) * cell
        y = origin[1] + (np.arange(rows) + 0.5) * cell
        empty, solid = grid == 1, grid == 2
        for px, py in [*data['trail'][-400:], data['robot'][:2]]:       # where it has stood
            near = (x[None, :] - px) ** 2 + (y[:, None] - py) ** 2 < STOOD ** 2
            empty |= near & ~solid
        beside = np.zeros_like(empty)                                    # unexplored ground next to empty floor
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                beside |= np.roll(np.roll(empty, dy, 0), dx, 1)
        edge = beside & ~empty & ~solid
        r, c = np.nonzero(solid | edge if floor else solid)
        centres = self.feed.to_room(np.stack([x[c], y[r]], 1))
        halves = [(cell / 4, cell / 4)] * len(centres)          # the surface is somewhere inside the cell
        tops = [1.0] * len(centres)
        for item in data['objects']:                                     # a table top is above what the LiDAR sees
            furniture = item['name'] in HIDDEN
            if furniture or item['z'] < 0.3:
                centres = np.vstack([centres, self.feed.to_room((item['x'], item['y']))])
                spare = BLED if furniture else 0.0
                halves.append((max(item['w'] / 2 - spare, 0.05), max(item['h'] / 2 - spare, 0.05)))
                tops.append(1.0 if furniture else 0.2)
        if not floor:
            set_map(centres, halves, tops, np.zeros((0, 2), int), np.zeros(0, bool))
            return
        # the places to walk to: a grid over the known floor, in the room's coordinates
        seen = self.feed.to_room(np.stack([x[empty.any(0)][[0, -1, 0, -1]], y[empty.any(1)][[0, 0, -1, -1]]], 1))
        lo, hi = np.floor(seen.min(0) / STEP).astype(int), np.ceil(seen.max(0) / STEP).astype(int)
        i, j = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
        spots = np.stack([i.ravel(), j.ravel()], 1)
        on_map = self.feed.to_map(spots * STEP)
        col = np.clip(((on_map[:, 0] - origin[0]) / cell).astype(int), 0, cols - 1)
        row = np.clip(((on_map[:, 1] - origin[1]) / cell).astype(int), 0, rows - 1)
        stood = self.feed.to_room([*data['trail'][-400:], data['robot'][:2]])
        set_map(centres, halves, tops, spots, empty[row, col], stood)

    def items(self, name):
        """the things of this name on the map: dict(key, name, xy, z, half), xy placed round the robot"""
        data = self.feed.latest
        if data is None or self.feed.anchor is None:
            return []
        colour, _, kind = name.rpartition(' ') if name in ('red chair', 'blue chair') else ('', '', name)
        out = []
        for item in data['objects']:
            if item['name'] != kind:
                continue
            red, _, blue = item['colour']
            if colour and (red > blue) != (colour == 'red'):
                continue
            out.append(dict(key=item['key'], name=name, xy=self.feed.to_room((item['x'], item['y']))[0], z=item['z'],
                            half=np.array([item['w'], item['h']]) / 2))
        return out

    def find(self, name, near):
        return min(self.items(name), key=lambda i: np.linalg.norm(i['xy'] - near), default=None)

    def forget(self, name, near, within=0.6):
        """take the things of this name round 'near' off the map: picked up, put down, or not there after all"""
        gone = {i['key'] for i in self.items(name) if np.linalg.norm(i['xy'] - near) < within}
        for key in gone:
            self.feed.client.forget(key)
        if gone and self.feed.latest:
            self.feed.latest['objects'] = [o for o in self.feed.latest['objects'] if o['key'] not in gone]
