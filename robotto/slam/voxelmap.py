"""A map of small cubes. Each remembers the average of its points and, if they lie on a surface, which way it faces."""
import numpy as np

SIZE = 0.15
NEAR = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])


class VoxelMap:
    def __init__(self, points):
        cells = np.floor(points / SIZE).astype(np.int64)
        self.low = cells.min(0) - 2
        self.shape = cells.max(0) - self.low + 3
        flat = self.flatten(cells - self.low)
        used, inverse, count = np.unique(flat, return_inverse=True, return_counts=True)
        inverse = inverse.ravel()
        n = len(used)
        mean = np.stack([np.bincount(inverse, points[:, i], n) for i in range(3)], 1) / count[:, None]
        d = points - mean[inverse]
        cov = np.zeros((n, 3, 3))
        for i in range(3):
            for j in range(i, 3):
                cov[:, i, j] = cov[:, j, i] = np.bincount(inverse, d[:, i] * d[:, j], n) / count
        spread, axes = np.linalg.eigh(cov)
        self.mean, self.normal = mean, axes[:, :, 0]
        self.flat = (count >= 5) & (spread[:, 0] < 0.3 * spread[:, 1]) & (spread[:, 1] > 2e-4) & (spread[:, 0] < 0.035 ** 2)

        # a full table of cube numbers makes looking them up quick; empty cubes point at an average far away
        self.table = np.full(int(np.prod(self.shape)), n, dtype=np.int32)
        good = count >= 3
        self.table[used[good]] = np.nonzero(good)[0]
        self.averages = np.vstack([mean, [[1e5, 1e5, 1e5]]]).astype(np.float32)
        self.around = self.flatten(NEAR)

    def flatten(self, cells):
        return (cells[..., 0] * self.shape[1] + cells[..., 1]) * self.shape[2] + cells[..., 2]

    def match(self, points):
        """for each point the closest cube average among its own cube and the 26 round it: (number, distance)"""
        cells = np.floor(points / SIZE).astype(np.int64) - self.low
        np.clip(cells, 1, self.shape - 2, out=cells)
        at = self.table.take(self.flatten(cells)[:, None] + self.around[None])
        gap = self.averages.take(at, axis=0) - points[:, None, :].astype(np.float32)
        dist = np.einsum('ijk,ijk->ij', gap, gap)
        best = dist.argmin(1)
        row = np.arange(len(points))
        found, dist = at[row, best], np.sqrt(dist[row, best]).astype(float)
        return np.minimum(found, len(self.mean) - 1), np.where(found < len(self.mean), dist, 1e5)
