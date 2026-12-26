"""The head depth camera (RealSense D435i)."""
import numpy as np

from ..config import DEPTH_MAX
from ..simulation import m, d


CAMERA = m.camera('realsense').id


def camera_capture(colour, depth):
    """colour and depth pictures from the head camera, and where the camera is"""
    for r in (colour, depth):
        r.update_scene(d, camera='realsense')
    return colour.render().copy(), depth.render().copy(), d.cam_xpos[CAMERA].copy(), d.cam_xmat[CAMERA].reshape(3, 3).copy()


# a smooth, even colour scale (after Google's "turbo")
STOPS = np.array([(48, 18, 59), (70, 107, 227), (40, 187, 236), (50, 241, 151), (164, 252, 59), (238, 207, 58), (251, 125, 33), (208, 47, 5), (122, 4, 2)])
SCALE = np.stack([np.interp(np.linspace(0, 1, 256), np.linspace(0, 1, len(STOPS)), STOPS[:, k]) for k in range(3)], 1).astype(np.uint8)


def depth_picture(z):
    """depth as colours: warm is near, cool is far, dark is out of range"""
    u = np.clip((z - 0.2) / (DEPTH_MAX - 0.2), 0, 1)
    img = SCALE[(235 - 205 * u).astype(int)]
    img[z > DEPTH_MAX] = (10, 12, 16)
    return img
