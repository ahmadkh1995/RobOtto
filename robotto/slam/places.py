"""Recognising a place: a fingerprint of how tall things are at each distance and direction ("scan context").

Turning on the spot only rotates the fingerprint's columns, so comparing all rotations also tells the heading.
"""
import numpy as np

RINGS, SECTORS, REACH = 14, 60, 3.5


def fingerprint(points, height):
    """points in the robot's frame; height: of the robot above the floor"""
    far = np.hypot(points[:, 0], points[:, 1])
    z = points[:, 2] + height
    use = (far < REACH) & (far > 0.25) & (z > 0.05)
    out = np.zeros((RINGS, SECTORS), np.float32)
    ring = (far[use] / REACH * RINGS).astype(int)
    sector = ((np.arctan2(points[use, 1], points[use, 0]) + np.pi) / (2 * np.pi) * SECTORS).astype(int) % SECTORS
    np.maximum.at(out, (ring, sector), np.minimum(z[use], 1.5).astype(np.float32))
    return out


def compare(a, b):
    """(difference from 0 to 1, how far b has to be turned in radians to look like a)"""
    turned = np.stack([np.roll(b, s, axis=1) for s in range(SECTORS)])
    top = np.einsum('src,rc->sc', turned, a)
    size = np.linalg.norm(turned, axis=1) * np.linalg.norm(a, axis=0)
    used = size > 1e-6
    score = np.where(used, top / np.maximum(size, 1e-6), 0).sum(1) / np.maximum(used.sum(1), 1)
    best = int(score.argmax())
    return float(1 - score[best]), best * 2 * np.pi / SECTORS
