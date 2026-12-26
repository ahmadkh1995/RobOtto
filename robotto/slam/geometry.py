"""Poses as (x, y, z, yaw). Roll and pitch come from gravity (the motion sensor), so SLAM need not estimate them."""
import numpy as np


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


def transform(pose, points):
    """points given in the robot's own frame, moved to where they are on the map"""
    return points @ rz(pose[3]).T + pose[:3]


def compose(a, rel):
    """the pose that lies `rel` as seen from pose a"""
    out = np.empty(4)
    out[:3] = rz(a[3]) @ rel[:3] + a[:3]
    out[3] = wrap(a[3] + rel[3])
    return out


def between(a, b):
    """pose b as seen from pose a"""
    out = np.empty(4)
    out[:3] = rz(a[3]).T @ (b[:3] - a[:3])
    out[3] = wrap(b[3] - a[3])
    return out


def thin(points, size):
    """one point (the average) for every cube of the given size"""
    if not len(points):
        return points
    key = np.floor(points / size).astype(np.int64) + 2000
    key = (key[:, 0] * 4001 + key[:, 1]) * 4001 + key[:, 2]
    _, inverse, count = np.unique(key, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    return np.stack([np.bincount(inverse, points[:, i]) for i in range(3)], 1) / count[:, None]
