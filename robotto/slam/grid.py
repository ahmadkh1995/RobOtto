"""The floor plan as probabilities: every ray makes the cells it crosses more likely empty, and the cell it
ends in more likely occupied."""
import numpy as np

CELL, SPAN = 0.08, 20.0
N = int(SPAN / CELL)
HIT, MISS, LIMIT = 0.85, -0.3, 3.5


def cells(xy):
    return np.clip(((xy + SPAN / 2) / CELL).astype(int), 0, N - 1)


class Grid:
    def __init__(self):
        self.odds = np.zeros((N, N), np.float32)          # [row = y, column = x]
        self.seen = np.zeros((N, N), bool)

    def add(self, origin, points):
        """origin: where the LiDAR was; points: where its rays ended, both in map coordinates"""
        rel = points[:, :2] - origin[:2]
        far = np.linalg.norm(rel, axis=1)
        keep = (far < 4.5) & (far > 0.3)
        rel, points, far = rel[keep], points[keep], far[keep]
        if not len(rel):
            return
        free = np.zeros((N, N), bool)
        steps = (np.arange(56) + 0.5) / 56
        short = np.maximum(far - CELL, 0) / np.maximum(far, 1e-6)
        along = origin[:2] + rel[:, None, :] * (steps[None, :, None] * short[:, None, None])
        c = cells(along.reshape(-1, 2))
        free[c[:, 1], c[:, 0]] = True
        hit = np.zeros((N, N), np.int16)
        solid = (points[:, 2] > 0.06) & (points[:, 2] < 1.6)
        c = cells(points[solid, :2])
        np.add.at(hit, (c[:, 1], c[:, 0]), 1)
        low = cells(points[~solid, :2])
        free[low[:, 1], low[:, 0]] = True
        occupied = hit >= 2
        self.seen |= free | occupied
        self.odds[occupied] += HIT
        self.odds[free & ~occupied & (hit == 0)] += MISS
        np.clip(self.odds, -LIMIT, LIMIT, out=self.odds)

    def seen_through(self, points):
        """share of these points that lie where earlier rays passed freely - high if the pose is wrong"""
        solid = points[(points[:, 2] > 0.1) & (points[:, 2] < 1.6)]
        if len(solid) < 30:
            return 1.0
        c = cells(solid[:, :2])
        free = self.odds < -1.0
        near = free.copy()                        # a cube counts only if its neighbours are empty too
        for axis in (0, 1):
            near &= np.roll(free, 1, axis) & np.roll(free, -1, axis)
        return float(near[c[:, 1], c[:, 0]].mean())

    def locate(self, points, turns=72, most=8):
        """Where on the floor plan would these points (robot frame, z from the floor) fit? Every position and
        heading is tried at once: +1 for a point falling on something solid, -1 on floor known to be empty.
        Returns the best [(score, x, y, yaw)], well apart from each other."""
        solid = points[(points[:, 2] > 0.1) & (points[:, 2] < 1.6), :2]
        rows, cols = np.nonzero(self.seen)
        if len(solid) < 40 or not len(rows):
            return []
        r0, c0 = rows.min(), cols.min()
        height, width = rows.max() + 1 - r0, cols.max() + 1 - c0
        odds = self.odds[r0:r0 + height, c0:c0 + width]
        size = int(2 ** np.ceil(np.log2(max(height, width) + 2 * 4.6 / CELL)))
        full = np.zeros((size, size), np.float32)
        part = full[:height, :width]
        part[odds < -1.0] = -0.6
        solid_map = (odds > 0.6).astype(np.float32)
        near = solid_map.copy()                                 # half marks for the cube next door
        for axis in (0, 1):
            near = np.maximum(near, 0.6 * np.roll(solid_map, 1, axis))
            near = np.maximum(near, 0.6 * np.roll(solid_map, -1, axis))
        part[near > 0] = near[near > 0]
        spectrum = np.fft.rfft2(full)
        found = []
        for yaw in np.arange(turns) * 2 * np.pi / turns:
            c, s = np.cos(yaw), np.sin(yaw)
            q = np.floor((solid @ np.array([[c, s], [-s, c]])) / CELL + 0.5).astype(int) % size
            scan = np.zeros((size, size), np.float32)
            scan[q[:, 1], q[:, 0]] = 1
            score = np.fft.irfft2(spectrum * np.conj(np.fft.rfft2(scan)), s=full.shape)[:height, :width] / scan.sum()
            score[self.odds[r0:r0 + height, c0:c0 + width] > -1.0] = -1       # the robot stands on empty floor
            for _ in range(2):
                v, u = np.unravel_index(int(score.argmax()), score.shape)
                found.append((float(score[v, u]), (c0 + u + 0.5) * CELL - SPAN / 2, (r0 + v + 0.5) * CELL - SPAN / 2, float(yaw)))
                score[max(v - 6, 0):v + 7, max(u - 6, 0):u + 7] = -1
        found.sort(reverse=True)
        out = []
        for f in found:
            if all(np.hypot(f[1] - o[1], f[2] - o[2]) > 0.4 or abs((f[3] - o[3] + np.pi) % (2 * np.pi) - np.pi) > 0.4 for o in out):
                out.append(f)
            if len(out) == most:
                break
        return out

    def crop(self):
        """(cells: 0 unknown, 1 free, 2 occupied; x of the left edge; y of the bottom edge; explored area)"""
        rows, cols = np.nonzero(self.seen)
        if not len(rows):
            return np.zeros((1, 1), np.uint8), 0.0, 0.0, 0.0
        r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
        out = self.seen[r0:r1, c0:c1].astype(np.uint8)
        out[self.odds[r0:r1, c0:c1] > 0.6] = 2
        return out, c0 * CELL - SPAN / 2, r0 * CELL - SPAN / 2, float(self.seen.sum()) * CELL ** 2
