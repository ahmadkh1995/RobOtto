"""The recognition picture: what the network sees, tinted and outlined."""
import numpy as np

from .detector import CLASSES

_HUES = dict(table=(190, 140, 100), laptop=(70, 190, 235), cup=(230, 120, 200), bottle=(60, 200, 140), book=(100, 130, 240),
             apple=(235, 80, 80), banana=(235, 215, 70), orange=(240, 150, 50), bowl=(60, 215, 205), phone=(165, 120, 240),
             chair=(215, 90, 120), sofa=(130, 190, 120), pillow=(225, 225, 120), shelf=(195, 150, 110), tv=(80, 140, 235),
             lamp=(240, 200, 140), plant=(70, 170, 80), stool=(240, 140, 80), clock=(235, 100, 160), crate=(200, 170, 90),
             cabinet=(120, 150, 210), vase=(200, 110, 235), bin=(160, 160, 180), ball=(240, 190, 60), suitcase=(190, 70, 140),
             bag=(70, 180, 180), shoe=(225, 120, 120))
TINTS = np.array([(0, 0, 0) if n == 'background' else _HUES.get(n, (150, 110, 170)) for n in CLASSES], np.uint8)


def draw(rgb, labels, sure, depth):
    """rgb: camera picture 640 wide; labels, sure: from the network at half that; depth at half size.
    Returns (picture, [(text, x, y, colour)], caption)."""
    h, w = labels.shape
    small = rgb[:h * 2, :w * 2]
    cls = np.where(sure > 0.6, labels, 0)
    big = np.repeat(np.repeat(cls, 2, 0), 2, 1)
    photo = small.astype(np.float32)
    grey = photo @ np.array([0.3, 0.55, 0.15], np.float32)
    img = np.repeat(grey[..., None] * 0.55, 3, axis=2)                # the room in quiet grey, the objects in colour
    thing = big > 0
    img[thing] = 0.5 * photo[thing] + 0.5 * TINTS[big[thing]]
    edge = np.zeros(big.shape, bool)
    edge[1:] |= big[1:] != big[:-1]; edge[:, 1:] |= big[:, 1:] != big[:, :-1]
    edge &= thing
    img[edge] = TINTS[big[edge]]
    labels_out, found = [], []
    for c in np.unique(cls[cls > 0]):
        ys, xs = np.nonzero(cls == c)
        if len(ys) < 25:
            continue
        z = depth[ys, xs]
        z = z[z > 0]
        conf = float(np.mean(sure[ys, xs]))
        found.append((len(ys), c, int(np.median(xs)), int(np.percentile(ys, 3)), float(np.median(z)) if len(z) else 0.0, conf))
    for _, c, x, y, dist, conf in sorted(found, reverse=True):
        labels_out.append((f'{CLASSES[c].capitalize()}  {conf * 100:.0f}%  {dist:.1f} m', x * 2 - 20, y * 2, tuple(int(v) for v in TINTS[c])))
    return img.astype(np.uint8), labels_out, 'Recognised by the neural network:  class, certainty, distance'
