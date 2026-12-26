"""Pose graph: keyframes joined by measured steps. When the robot recognises a place, a new link closes the
loop, and all poses are adjusted together so that every measurement is honoured as well as possible."""
import numpy as np

from .geometry import rz, wrap, between


class PoseGraph:
    def __init__(self):
        self.edges = []                      # (i, j, step measured from i to j, weights, is it a loop?)

    def add(self, i, j, step, sigma_xy, sigma_z, sigma_yaw, loop=False):
        info = 1.0 / np.array([sigma_xy, sigma_xy, sigma_z, sigma_yaw]) ** 2
        self.edges.append((i, j, np.array(step, float), info, loop))

    def optimise(self, poses, floor=None, iterations=15):
        """poses: N x 4 (changed in place); floor: {index: height} for keyframes made standing on it.
        Loop links that disagree badly with everything else are turned down (dynamic covariance scaling)."""
        n = len(poses)
        for _ in range(iterations):
            H = np.zeros((4 * n, 4 * n))
            b = np.zeros(4 * n)
            for i, j, z, info, loop in self.edges:
                a, c = poses[i], poses[j]
                R = rz(a[3]).T
                e = between(a, c) - z
                e[3] = wrap(e[3])
                A = np.zeros((4, 4)); B = np.zeros((4, 4))
                A[:3, :3], B[:3, :3] = -R, R
                d = c[:3] - a[:3]
                s, co = np.sin(a[3]), np.cos(a[3])
                A[:3, 3] = np.array([[-s, co, 0], [-co, -s, 0], [0, 0, 0]]) @ d
                A[3, 3], B[3, 3] = -1, 1
                w = info
                if loop:
                    chi = float(e @ (info * e))
                    w = info * min(1.0, 2 * 12.0 / (12.0 + chi)) ** 2
                for p, Jp in ((i, A), (j, B)):
                    b[4 * p:4 * p + 4] += Jp.T @ (w * e)
                    for q, Jq in ((i, A), (j, B)):
                        H[4 * p:4 * p + 4, 4 * q:4 * q + 4] += Jp.T @ (w[:, None] * Jq)
            for k, height in (floor or {}).items():
                H[4 * k + 2, 4 * k + 2] += 1 / 0.01 ** 2
                b[4 * k + 2] += (poses[k, 2] - height) / 0.01 ** 2
            H[:4, :4] += np.eye(4) * 1e9             # the first pose defines where the map is
            step = -np.linalg.solve(H + np.eye(4 * n) * 1e-6, b).reshape(n, 4)
            poses += step
            poses[:, 3] = wrap(poses[:, 3])
            if np.abs(step).max() < 1e-4:
                break
