"""The 3D LiDAR under the head and its point-cloud picture."""
import numpy as np
import mujoco

from ..simulation import m, d, st, TORSO


LIDAR = m.site('lidar').id

# for each geom (and, last, "nothing"): the body number if it belongs to an object, else -1. The LiDAR filters out
# returns from the robot itself with it; nothing else in the program is told what a geom is.
GEOM_OBJECT = np.full(m.ngeom + 1, -1, np.int32)
for _g in range(m.ngeom):
    if m.body(m.geom_bodyid[_g]).name.startswith('obj:'):
        GEOM_OBJECT[_g] = m.geom_bodyid[_g]


SEE = np.array([1, 0, 1, 0, 0, 0], dtype=np.uint8)     # the room, and the robot's own legs and arms

RATE = 60000                                 # rays per second (a Livox Mid-360 sends 200 000)

CLOUD = 7000                                 # points shown in the small LiDAR view

scan = dict(n=0, cloud=np.zeros((0, 3)), image=np.full((22, 120, 3), 14, np.uint8), new=[])


def lidar_scan(dt):
    """the rays of the last dt seconds: 360 degrees round, 52 degrees down to 7 up (the sensor hangs upside down)"""
    count = int(np.clip(RATE * dt, 200, 3000))
    i = scan['n'] + np.arange(count); scan['n'] += count
    az = 2 * np.pi * ((i * 0.6180339887) % 1.0)
    el = np.radians(-52 + 59 * ((i * 0.7548776662) % 1.0))
    local = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=1)
    origin = d.site_xpos[LIDAR].copy()
    rays = local @ d.site_xmat[LIDAR].reshape(3, 3).T
    gid, far = np.zeros(count, dtype=np.int32), np.zeros(count)
    try:
        mujoco.mj_multiRay(m, d, origin, rays.ravel(), SEE, 1, TORSO, gid, far, None, count, 8.0)
    except TypeError:                                  # MuJoCo before 3.5 has no "normal" argument
        mujoco.mj_multiRay(m, d, origin, rays.ravel(), SEE, 1, TORSO, gid, far, count, 8.0)
    seen = far >= 0
    own = seen & (m.geom_bodyid[gid] > 0) & (GEOM_OBJECT[gid] < 0)       # its own legs, arms or propellers: filtered out
    good = seen & ~own & (far > 0.1) & (far < 8)
    col = (((180 - np.degrees(az)) % 360) / 3).astype(int) % 120
    row = np.clip(((7 - np.degrees(el)) / 59 * 22).astype(int), 0, 21)
    near = np.maximum(0.0, 1 - far / 4.5)
    colours = np.stack([34 + 150 * near, 52 + 170 * near, 86 + 169 * near], 1).astype(np.uint8)
    scan['image'][row[~good], col[~good]] = 14
    scan['image'][row[own], col[own]] = (38, 43, 54)
    scan['image'][row[good], col[good]] = colours[good]
    if good.any():
        hits = origin + far[good, None] * rays[good]
        scan['cloud'] = np.vstack([scan['cloud'], hits[::4]])[-CLOUD:]
        scan['new'] = scan['new'][-30:] + [(origin, hits)]      # for SLAM


HEIGHTS = np.array([0.0, 0.05, 0.3, 0.6, 0.9, 1.2])

COLOURS = np.array([(52, 78, 128), (66, 118, 196), (84, 170, 214), (128, 214, 200), (204, 222, 236), (240, 196, 122)])


def lidar_panel():
    """440 x 440 picture: what the LiDAR sees. Top: point cloud, robot's front pointing up.
    Bottom: the full 360 degrees unrolled (front in the middle); grey = blocked by the robot itself."""
    W, H = 440, 440
    img = np.full((H, W, 3), (13, 16, 22), np.uint8)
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
        show(ring, (48, 56, 72), 1)
    cloud = scan['cloud']
    if len(cloud):
        colour = np.stack([np.interp(cloud[:, 2], HEIGHTS, COLOURS[:, k]) for k in range(3)], 1).astype(np.uint8)
        show(cloud, colour, 2)
    img[164:176, W // 2 - 1:W // 2 + 2] = 255      # the sensor, with a tick towards the front
    img[169:172, W // 2 - 5:W // 2 + 6] = 255
    img[335:345] = (13, 16, 22)
    strip = np.repeat(np.repeat(scan['image'], 4, axis=0), 4, axis=1)[:, 20:460]
    img[345:345 + strip.shape[0]] = strip
    return img
