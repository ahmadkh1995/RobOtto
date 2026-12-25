"""Labels every object in the camera picture. The labels are ground truth from the simulator, not from a neural network."""
import numpy as np
import mujoco

from ..simulation import m, d, body_name


# The object numbers come straight from the simulator ("ground truth"): no neural network is involved.
CLASS_COLOURS = {'table': (170, 110, 60), 'laptop': (0, 200, 255), 'cup': (255, 80, 200), 'bottle': (0, 220, 120), 'book': (60, 100, 255),
                 'apple': (255, 40, 40), 'banana': (255, 230, 0), 'orange': (255, 140, 0), 'bowl': (0, 255, 230), 'phone': (170, 90, 255),
                 'chair': (230, 60, 90), 'sofa': (110, 200, 90), 'pillow': (250, 250, 90), 'shelf': (200, 140, 90), 'tv stand': (140, 90, 160),
                 'tv': (40, 120, 255), 'lamp': (255, 200, 120), 'plant': (30, 180, 40), 'stool': (255, 120, 40), 'clock': (255, 60, 150),
                 'crate': (210, 170, 60), 'cabinet': (100, 140, 220), 'vase': (210, 80, 255), 'bin': (150, 150, 170), 'ball': (255, 190, 20),
                 'suitcase': (200, 40, 130), 'bag': (30, 190, 190), 'shoe': (240, 100, 100), 'floor': (90, 80, 70), 'wall': (150, 150, 140),
                 'robot': (110, 60, 150)}

NAMES = list(CLASS_COLOURS)

PALETTE = np.array([CLASS_COLOURS[n] for n in NAMES] + [(14, 14, 14)], np.uint8)

# the same colours, a little calmer, for the picture
TINTS = (PALETTE * 0.72 + 0.28 * np.array([150, 160, 180])).astype(np.uint8)

GEOM_CLASS = np.full(m.ngeom + 1, len(NAMES), np.int32)

GEOM_OBJECT = np.full(m.ngeom + 1, -1, np.int32)      # body number, for things that get a box and a name


for g in range(m.ngeom):
    body = m.body(m.geom_bodyid[g]).name
    if body.startswith('obj:'):
        GEOM_CLASS[g], GEOM_OBJECT[g] = NAMES.index(body.split(':')[1]), m.geom_bodyid[g]
    elif m.geom_bodyid[g] > 0:
        GEOM_CLASS[g] = NAMES.index('robot')
    else:
        GEOM_CLASS[g] = NAMES.index('floor' if m.geom(g).name == 'floor' else 'wall')


def shrink(img, width, height):
    return img[np.arange(height) * img.shape[0] // height][:, np.arange(width) * img.shape[1] // width]


def segmentation_panel(rgb, z, seg, width, height):
    """the camera picture with every object tinted and outlined; the names are returned separately, so that
    the control centre can set them in real type: (picture, [(text, x, y, colour)], caption)"""
    geom = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
    geom = np.where(geom < 0, m.ngeom, geom)
    geom = shrink(geom, width, height)
    z = shrink(z, width, height)
    cls, obj = GEOM_CLASS[geom], GEOM_OBJECT[geom]
    photo = shrink(rgb, width, height).astype(np.float32)
    grey = photo @ np.array([0.3, 0.55, 0.15], np.float32)
    img = np.repeat(grey[..., None] * 0.55, 3, axis=2)             # the room in quiet grey, the objects in colour
    thing = obj >= 0
    img[thing] = 0.5 * photo[thing] + 0.5 * TINTS[cls[thing]]
    edge = np.zeros(obj.shape, bool)
    edge[1:] |= obj[1:] != obj[:-1]; edge[:, 1:] |= obj[:, 1:] != obj[:, :-1]
    edge &= thing
    img[edge] = TINTS[cls[edge]]
    found = []
    for body in np.unique(obj[thing]):
        ys, xs = np.nonzero(obj == body)
        if len(ys) >= 30 * width * height / (640 * 362):
            found.append((len(ys), body, xs.min(), ys.min(), np.median(z[ys, xs])))
    labels, on_table = [], []
    for _, body, x0, y0, dist in sorted(found, reverse=True):
        _, name, _, *where = m.body(body).name.split(':') + ['']
        if 'table' in where and d.xpos[body][2] < 0.44:
            on_table.append(name)
        labels.append((f'{name.capitalize()}  {dist:.1f} m', int(x0), int(y0), tuple(int(v) for v in TINTS[NAMES.index(name)])))
    caption = 'On the table:  ' + (', '.join(sorted(on_table)) or 'nothing in view')
    return img.astype(np.uint8), labels, caption


def visible(segment):
    segment.update_scene(d, camera='realsense')
    seg = segment.render()
    geom = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
    ids, count = np.unique(geom[geom >= 0], return_counts=True)
    names = {}
    for g, c in zip(ids, count):
        b = m.geom_bodyid[g]
        if body_name(b).startswith('obj:'):
            names[b] = names.get(b, 0) + c
    return [f'a {body_name(b).split(":")[1]}' for b, c in sorted(names.items(), key=lambda x: -x[1]) if c > 150][:8]
