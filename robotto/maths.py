"""Small geometry helpers."""
import numpy as np
import mujoco


smooth = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))

wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def rot(a): return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


heading_vec = lambda a: np.array([np.cos(a), np.sin(a)])

UP = np.array([0.0, 0, 1])


def quat_between(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    q = np.array([1 + a @ b, *np.cross(a, b)])
    if np.linalg.norm(q) < 1e-6:
        q = np.array([0.0, 1, 0, 0])
    return q / np.linalg.norm(q)


def matrix(q):
    R = np.zeros(9); mujoco.mju_quat2Mat(R, q); return R.reshape(3, 3)


def turn(axis, angle):
    q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, np.asarray(axis, float) / np.linalg.norm(axis), angle); return matrix(q)
