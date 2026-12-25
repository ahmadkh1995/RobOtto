"""Labels every object in the camera picture. The labels are ground truth from the simulator, not from a neural network."""
import numpy as np
import mujoco

from ..simulation import m, d, body_name
from ..ui.draw import shrink, write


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


def segmentation_panel(rgb, z, seg, width, height):
    """the camera picture with every object coloured, boxed and named, with its distance"""
    geom = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
    geom = np.where(geom < 0, m.ngeom, geom)
    geom = shrink(geom, width, height)
    z = shrink(z, width, height)
    cls, obj = GEOM_CLASS[geom], GEOM_OBJECT[geom]
    img = (0.4 * shrink(rgb, width, height) + 0.6 * PALETTE[cls]).astype(np.uint8)
    found = []
    for body in np.unique(obj[obj >= 0]):
        ys, xs = np.nonzero(obj == body)
        if len(ys) >= 30 * width * height / (640 * 362):
            found.append((len(ys), body, xs.min(), ys.min(), xs.max(), ys.max(), np.median(z[ys, xs])))
    labels, on_table = [], []
    for _, body, x0, y0, x1, y1, dist in sorted(found, reverse=True):
        _, name, _, *where = m.body(body).name.split(':') + ['']
        colour = PALETTE[NAMES.index(name)]
        img[y0, x0:x1 + 1] = img[y1, x0:x1 + 1] = colour
        img[y0:y1 + 1, x0] = img[y0:y1 + 1, x1] = colour
        if 'table' in where and d.xpos[body][2] < 0.44:
            on_table.append(name)
        text = f'{name} {dist:.1f}m'
        w = 6 * len(text) + 1
        x, y = int(np.clip(x0, 1, max(1, width - w - 1))), int(np.clip(y0 - 10, 1, height - 21))
        for step in range(12):                    # keep the names from covering each other
            if not any(x < a + c and a < x + w and y < b + 9 and b < y + 9 for a, b, c in labels):
                break
            y = min(y + 10, height - 21)
        write(img, text, x, y, (0, 0, 0), colour)
        labels.append((x, y, w))
    line, rows = 'ON TABLE:', []
    for name in sorted(on_table) or ['nothing in view']:
        if 6 * (len(line) + len(name) + 2) > width - 4:
            rows.append(line); line = ' '
        line += ' ' + name + ','
    rows.append(line.rstrip(','))
    for i, row in enumerate(rows):
        write(img, row, 2, height - 10 * (len(rows) - i) - 1, (255, 255, 255), (20, 20, 20))
    img[[0, -1]] = 120
    img[:, [0, -1]] = 120
    return img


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
