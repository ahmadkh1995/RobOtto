"""The head depth camera (RealSense D435i)."""
import numpy as np

from ..config import CW, DEPTH_MAX
from ..simulation import d


def camera_capture(colour, depth, segment):
    """colour, depth and object-number pictures from the head camera"""
    for r in (colour, depth, segment):
        r.update_scene(d, camera='realsense')
    return colour.render().copy(), depth.render().copy(), segment.render().copy()


def camera_views(rgb, z):
    """what the head camera sees: colour on top, depth underneath (red = near, blue = far)"""
    u = np.clip((z - 0.2) / (DEPTH_MAX - 0.2), 0, 1)
    jet = np.stack([np.clip(1.5 - np.abs(4 * u - k), 0, 1) for k in (1, 2, 3)], -1)
    jet = (255 * jet).astype(np.uint8)
    jet[z > DEPTH_MAX] = 18
    img = np.concatenate([rgb, np.full((4, CW, 3), 120, np.uint8), jet])
    img[[0, -1]] = 120
    img[:, [0, -1]] = 120
    return img
