"""The head depth camera (RealSense D435i)."""
import numpy as np

from ..config import DEPTH_MAX
from ..simulation import d


def camera_capture(colour, depth, segment):
    """colour, depth and object-number pictures from the head camera"""
    for r in (colour, depth, segment):
        r.update_scene(d, camera='realsense')
    return colour.render().copy(), depth.render().copy(), segment.render().copy()


def depth_picture(z):
    """depth as colours: red is near, blue is far, black is out of range"""
    u = np.clip((z - 0.2) / (DEPTH_MAX - 0.2), 0, 1)
    jet = np.stack([np.clip(1.5 - np.abs(4 * u - k), 0, 1) for k in (1, 2, 3)], -1)
    jet = (255 * jet).astype(np.uint8)
    jet[z > DEPTH_MAX] = 18
    return jet
