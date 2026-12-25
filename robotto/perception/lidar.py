"""The 3D LiDAR under the head and its point-cloud picture."""
import numpy as np
import mujoco

from ..simulation import m, d, st, TORSO
from .segmentation import GEOM_OBJECT


LIDAR = m.site('lidar').id


SEE = np.array([1, 0, 1, 0, 0, 0], dtype=np.uint8)     # the room, and the robot's own legs and arms

RAYS = 600                                   # rays per step

CLOUD = 7000                                 # points shown in the small LiDAR view

scan = dict(n=0, cloud=np.zeros((0, 3)), image=np.full((22, 120, 3), 18, np.uint8), new=[])


def lidar_scan():
    """one slice of the sweep: 360 degrees round, 52 degrees down to 7 up (the sensor hangs upside down)"""
    i = scan['n'] + np.arange(RAYS); scan['n'] += RAYS
    az = 2 * np.pi * ((i * 0.6180339887) % 1.0)
    el = np.radians(-52 + 59 * ((i * 0.7548776662) % 1.0))
    local = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=1)
    origin = d.site_xpos[LIDAR].copy()
    gid = np.zeros(1, dtype=np.int32)
    hits = []
    col = (((180 - np.degrees(az)) % 360) / 3).astype(int) % 120
    row = np.clip(((7 - np.degrees(el)) / 59 * 22).astype(int), 0, 21)
    for v, c, rw in zip(local @ d.site_xmat[LIDAR].reshape(3, 3).T, col, row):
        r = mujoco.mj_ray(m, d, origin, v, SEE, 1, TORSO, gid)
        if r >= 0 and m.geom_bodyid[gid[0]] > 0 and GEOM_OBJECT[gid[0]] < 0:      # its own legs, arms or propellers: filtered out
            scan['image'][rw, c] = (95, 40, 120)
        elif 0.1 < r < 8:
            hits.append(origin + r * v)
            near = max(0.0, 1 - r / 4.5)
            scan['image'][rw, c] = (int(60 + 195 * near), int(60 + 150 * near), int(70 + 40 * near))
        else:
            scan['image'][rw, c] = 18
    if hits:
        scan['cloud'] = np.vstack([scan['cloud'], hits])[-CLOUD:]
        scan['new'] = scan['new'][-30:] + [(origin, np.array(hits))]      # for the map

HEIGHTS = np.array([0.0, 0.05, 0.3, 0.6, 0.9, 1.2])

COLOURS = np.array([(60, 90, 170), (50, 170, 200), (80, 210, 110), (240, 220, 70), (250, 140, 40), (240, 60, 60)])


def lidar_panel():
    """440 x 440 picture: what the LiDAR sees. Top: point cloud, robot's front pointing up.
    Bottom: the full 360 degrees unrolled (front in the middle); purple = blocked by the robot itself."""
    W, H = 440, 440
    img = np.full((H, W, 3), 14, np.uint8)
    origin = d.site_xpos[LIDAR]
    ch, sh = np.cos(st['heading']), np.sin(st['heading'])
    tilt = np.radians(50)

    def show(points, colour, size):
        rel = points - origin
        ahead = rel[:, 0] * ch + rel[:, 1] * sh
        left = -rel[:, 0] * sh + rel[:, 1] * ch
        x = (W / 2 - left * 72).astype(int)
        y = (170 - (ahead * np.sin(tilt) + rel[:, 2] * np.cos(tilt)) * 72).astype(int)
        ok = (x >= 0) & (x < W - size) & (y >= 0) & (y < 335 - size)
        colour = np.broadcast_to(colour, (len(points), 3))
        for dx in range(size):
            for dy in range(size):
                img[y[ok] + dy, x[ok] + dx] = colour[ok]

    ang = np.linspace(0, 2 * np.pi, 500)
    for radius in (1, 2, 3):                       # distance rings on the floor, every metre
        ring = np.stack([origin[0] + radius * np.cos(ang), origin[1] + radius * np.sin(ang), np.zeros_like(ang)], 1)
        show(ring, (55, 55, 62), 1)
    cloud = scan['cloud']
    if len(cloud):
        colour = np.stack([np.interp(cloud[:, 2], HEIGHTS, COLOURS[:, k]) for k in range(3)], 1).astype(np.uint8)
        show(cloud, colour, 2)
    img[164:176, W // 2 - 1:W // 2 + 2] = 255      # the sensor, with a tick towards the front
    img[169:172, W // 2 - 5:W // 2 + 6] = 255
    img[336:339] = 90
    strip = np.repeat(np.repeat(scan['image'], 4, axis=0), 4, axis=1)[:, 20:460]
    img[345:345 + strip.shape[0]] = strip
    img[[0, -1]] = 120
    img[:, [0, -1]] = 120
    return img
