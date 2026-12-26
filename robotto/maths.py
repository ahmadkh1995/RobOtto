"""Small geometry helpers."""
import math
import numpy as np
import mujoco


smooth = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))

wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def rot(a): return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


heading_vec = lambda a: np.array([np.cos(a), np.sin(a)])

UP = np.array([0.0, 0, 1])


def cross(a, b):
    """the cross product of two 3-vectors (np.cross is many times slower for a single pair)"""
    a0, a1, a2 = a
    b0, b1, b2 = b
    return np.array([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0])


def quat_between(a, b):
    a, b = a / math.sqrt(a @ a), b / math.sqrt(b @ b)
    q = np.array([1 + a @ b, *cross(a, b)])
    if q @ q < 1e-12:
        q = np.array([0.0, 1, 0, 0])
    return q / math.sqrt(q @ q)


def matrix(q):
    R = np.zeros(9); mujoco.mju_quat2Mat(R, q); return R.reshape(3, 3)


def turn(axis, angle):
    q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, np.asarray(axis, float) / np.linalg.norm(axis), angle); return matrix(q)
