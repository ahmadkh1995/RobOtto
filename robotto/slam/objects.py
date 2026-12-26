"""The objects on the map, built up from many camera pictures.

One picture gives a class for every pixel (the network) and a distance (the depth camera): together, small
clouds of points with a name. Sightings of the same thing are merged; a thing is believed after a few of
them, and forgotten again if it is looked for where it should be and is no longer there. Each one is tied
to a keyframe, so that closing a loop moves it together with the map.
"""
import numpy as np

from .detector import CLASSES, HEIGHT, WIDTH
from .geometry import rz, ry, compose, between

FOCAL = (362 / 2) / 2 / np.tan(np.radians(42) / 2)          # D435i colour camera, at half size
CX, CY = WIDTH / 2, 362 / 4
FURNITURE = {'table', 'chair', 'sofa', 'shelf', 'tv stand', 'tv', 'lamp', 'plant', 'stool', 'crate', 'cabinet', 'bin', 'suitcase'}
LARGEST = dict(sofa=2.3, table=1.3, shelf=1.2, **{'tv stand': 1.5, 'tv': 1.0})
NEAR, FAR, SURE, BELIEVE = 0.38, 3.2, 0.8, 3
SMALLEST = dict(chair=0.22, sofa=0.5, table=0.25, shelf=0.25, tv=0.25, cabinet=0.25, **{'tv stand': 0.3})   # longest side, metres
CELL = 0.1


def clusters(points, size=CELL):
    """splits a cloud into pieces that hang together: a list of index arrays"""
    cell = np.floor(points / size).astype(int)
    boxes = {}
    for i, c in enumerate(map(tuple, cell.tolist())):
        boxes.setdefault(c, []).append(i)
    out = []
    while boxes:
        start, members = boxes.popitem()
        todo, members = [start], list(members)
        while todo:
            x, y, z = todo.pop()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        key = (x + dx, y + dy, z + dz)
                        if key in boxes:
                            members += boxes.pop(key)
                            todo.append(key)
        out.append(np.array(members))
    return out


class Landmarks:
    def __init__(self):
        self.items, self.count, self.seen_now = [], 0, []

    def place(self, item, keyframes):
        """centre of a landmark on the map as it is now"""
        return compose(keyframes[item['anchor']].pose, item['local'])[:3]

    def anchor(self, item, centre, keyframes, k):
        item['anchor'], item['local'] = k, between(keyframes[k].pose, np.array([*centre, 0.0]))

    def observe(self, labels, sure, camera, pose, keyframes):
        """labels, sure: from the network; camera: depth and where the camera is; pose: where the robot is"""
        depth = camera['depth'][:HEIGHT, :WIDTH]
        jump = np.zeros_like(depth)                                   # distance jumps mark outlines, where labels bleed
        jump[:, 1:] = np.abs(np.diff(depth, axis=1)); jump[1:] = np.maximum(jump[1:], np.abs(np.diff(depth, axis=0)))
        ok = (labels > 0) & (sure > SURE) & (depth > NEAR) & (depth < FAR) & (jump < 0.04 * depth + 0.02)
        ok[1:] &= labels[1:] == labels[:-1]; ok[:-1] &= labels[:-1] == labels[1:]
        ok[:, 1:] &= labels[:, 1:] == labels[:, :-1]; ok[:, :-1] &= labels[:, :-1] == labels[:, 1:]
        v, u = np.nonzero(ok[::2, ::2])
        v, u = v * 2, u * 2
        z = depth[v, u]
        local = np.stack([(u + 0.5 - CX) / FOCAL * z, -(v + 0.5 - CY) / FOCAL * z, -z], 1)
        body = local @ camera['rotation'].T + camera['position']
        world = (body @ ry(camera['pitch']).T) @ rz(pose[3]).T + pose[:3]
        sightings, classes = [], labels[v, u]
        colours = camera['rgb'][v * 2, u * 2].astype(float)
        for c in np.unique(classes):
            use = np.nonzero(classes == c)[0]
            if len(use) < 8:
                continue
            for part in clusters(world[use]):
                if len(part) < 8:
                    continue
                pts, zs = world[use[part]], z[use[part]]
                lo, hi = np.percentile(pts, [3, 97], axis=0)
                if (lo + hi)[2] / 2 > 2.0 or hi[2] < -0.05:
                    continue
                sightings.append(dict(name=CLASSES[c], lo=lo, hi=hi, weight=len(part) / max(float(np.median(zs)), 0.5) ** 2,
                                      colour=colours[use[part]].mean(axis=0)))
        self.seen_now = [s['name'] for s in sorted(sightings, key=lambda s: -s['weight'])]
        matched = set()
        k = len(keyframes) - 1
        for s in sorted(sightings, key=lambda s: -s['weight']):
            self.merge_in(s, keyframes, k, matched)
        self.forget(matched, depth, labels, camera, pose, keyframes)
        self.tidy(keyframes)

    def merge_in(self, s, keyframes, k, matched):
        name, centre, half = s['name'], (s['lo'] + s['hi']) / 2, (s['hi'] - s['lo']) / 2
        big = name in FURNITURE
        best, gap_best = None, 1e9
        for item in self.items:
            if item['name'] != name:
                continue
            old = self.place(item, keyframes)
            gap = np.linalg.norm(np.maximum(np.abs(old[:2] - centre[:2]) - (item['half'][:2] + half[:2] if big else 0), 0))
            if gap < (0.15 if big else 0.22) and gap < gap_best:
                best, gap_best = item, gap
        if best is None:
            self.count += 1
            item = dict(key=self.count, name=name, half=half, weight=s['weight'], hits=1, misses=0, colour=s['colour'])
            self.anchor(item, centre, keyframes, k)
            self.items.append(item)
            matched.add(item['key'])
            return
        old = self.place(best, keyframes)
        if big:                                             # furniture is seen a side at a time: the box grows
            lo = np.minimum(old - best['half'], s['lo']); hi = np.maximum(old + best['half'], s['hi'])
            most = LARGEST.get(name, 0.7)
            middle = (lo + hi) / 2
            size = np.minimum(hi - lo, [most, most, 2.5])
            centre, half = middle, size / 2
        else:
            share = s['weight'] / (min(best['weight'], 12 * s['weight']) + s['weight'])
            centre = old + share * (centre - old)
            half = best['half'] + share * (half - best['half'])
        best.update(half=half, weight=best['weight'] + s['weight'], misses=max(best['misses'] - 2, 0),
                    colour=0.8 * best['colour'] + 0.2 * s['colour'])
        if best['key'] not in matched:
            best['hits'] += 1
            matched.add(best['key'])
        self.anchor(best, centre, keyframes, k)

    def forget(self, matched, depth, labels, camera, pose, keyframes):
        """looked straight at its place, nothing in the way, and not there: count that against it"""
        for item in list(self.items):
            if item['key'] in matched:
                continue
            p = self.place(item, keyframes)
            body = ((p - pose[:3]) @ rz(pose[3])) @ ry(camera['pitch'])
            local = (body - camera['position']) @ camera['rotation']
            z = -local[2]
            if not 0.55 < z < 2.2:
                continue
            u, v = int(CX + FOCAL * local[0] / z), int(CY - FOCAL * local[1] / z)
            if not (24 <= u < WIDTH - 24 and 20 <= v < HEIGHT - 20):
                continue
            if depth[v, u] < z - 0.2 - item['half'][:2].max():             # something stands in front
                continue
            if np.any(labels[v - 12:v + 13, u - 12:u + 13] == CLASSES.index(item['name'])):
                continue
            item['misses'] += 1
            if item['misses'] > 5 and item['misses'] > 0.6 * item['hits']:
                self.items.remove(item)

    def remove(self, key):
        """the robot has taken it away itself"""
        self.items = [item for item in self.items if item['key'] != key]

    def tidy(self, keyframes):
        """two records of one thing become one; a weak second name for the same spot is dropped"""
        for a in list(self.items):
            for b in list(self.items):
                if a is b or a not in self.items or b not in self.items or a['hits'] < b['hits']:
                    continue
                pa, pb = self.place(a, keyframes), self.place(b, keyframes)
                big = a['name'] in FURNITURE
                if a['name'] == b['name']:
                    reach = (a['half'][:2] + b['half'][:2]) * 0.8 if big else 0.0
                    if np.linalg.norm(np.maximum(np.abs(pa[:2] - pb[:2]) - reach, 0)) < (0.05 if big else 0.14):
                        a['hits'] += b['hits'] // 2
                        self.items.remove(b)
                elif np.linalg.norm(pa - pb) < 0.1 and b['hits'] * 3 < a['hits']:
                    self.items.remove(b)

    def part_of_another(self, item, centre, keyframes):
        """furniture does not stand inside other furniture: such a sighting is a piece of the bigger thing"""
        for other in self.items:
            if other is item or other['name'] not in FURNITURE or other['name'] == item['name'] or other['hits'] < BELIEVE:
                continue
            bigger = np.prod(other['half'] + 0.05) > 2 * np.prod(item['half'] + 0.05)
            if bigger and np.all(np.abs(centre - self.place(other, keyframes)) < other['half'] + 0.06):
                return True
        return False

    def listing(self, pose, keyframes):
        out = []
        for item in self.items:
            if item['hits'] < BELIEVE or 2 * item['half'][:2].max() < SMALLEST.get(item['name'], 0.0):
                continue
            p = self.place(item, keyframes)
            if item['name'] in FURNITURE and self.part_of_another(item, p, keyframes):
                continue
            if item['name'] not in FURNITURE and p[2] < 0.03 and item['half'][2] < 0.015:      # a mark on the floor, not a thing
                continue
            out.append(dict(key=item['key'], name=item['name'], x=float(p[0]), y=float(p[1]), z=float(p[2]),
                            w=float(2 * item['half'][0]), h=float(2 * item['half'][1]), movable=item['name'] not in FURNITURE,
                            distance=float(np.linalg.norm(p[:2] - pose[:2])),
                            colour=tuple(float(c) for c in item['colour'])))
        return out
