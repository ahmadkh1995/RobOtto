"""The microphone symbol next to Send: grey when it is quiet, green with a ring that follows the voice
while you talk, amber while the words are being worked out, crossed out when there is no microphone."""
import tkinter as tk

import numpy as np

W, H = 44, 36
LOOK = dict(off=(255, 107, 107), loading=(70, 82, 96), idle=(134, 148, 165), talking=(95, 211, 141), thinking=(255, 207, 102))
TIPS = dict(off='no microphone', loading='microphone starting', idle='not talking', talking='you are talking', thinking='working it out')


def picture(state, level, back):
    """drawn by distance to the shapes, so that the edges are smooth"""
    y, x = np.mgrid[0:H, 0:W] + 0.5
    x, y = x - W / 2, y - H / 2
    img = np.ones((H, W, 3)) * np.array(back, float)

    def paint(distance, colour, strength=1.0):
        a = np.clip(0.5 - distance, 0, 1)[..., None] * strength
        img[:] = img * (1 - a) + np.array(colour, float) * a

    def line(x0, y0, x1, y1):
        ax, ay = x1 - x0, y1 - y0
        t = np.clip(((x - x0) * ax + (y - y0) * ay) / (ax * ax + ay * ay), 0, 1)
        return np.hypot(x - x0 - t * ax, y - y0 - t * ay)

    colour = LOOK[state]
    round_ = np.hypot(x, y)
    if state == 'talking':                                   # the louder, the wider
        paint(round_ - (12 + 6 * level), colour, 0.22)
        paint(np.abs(round_ - (12 + 6 * level)) - 0.8, colour, 0.7)
    paint(line(0, -8, 0, -2) - 4.2, colour)                  # the microphone itself
    arc = np.where(y >= -2, np.abs(np.hypot(x, y + 2) - 7.5), np.hypot(np.abs(x) - 7.5, y + 2))
    paint(arc - 1.1, colour)                                 # its holder
    paint(line(0, 6, 0, 11) - 1.1, colour)
    paint(line(-4, 11.5, 4, 11.5) - 1.1, colour)
    if state == 'off':
        paint(line(-11, -12, 11, 12) - 2.6, back)
        paint(line(-11, -12, 11, 12) - 1.2, colour)
    return img.round().astype(np.uint8)


class Mic(tk.Label):
    def __init__(self, parent, back):
        super().__init__(parent, bg=back, bd=0)
        self.back = tuple(int(back[i:i + 2], 16) for i in (1, 3, 5))
        self.state, self.level, self.image = None, 0.0, None
        self.show('loading', 0.0)

    def show(self, state, level):
        level = max(level, self.level * 0.6) if state == 'talking' else 0.0     # the ring falls back gently
        if state == self.state and abs(level - self.level) < 0.03:
            return
        self.state, self.level = state, level
        self.image = tk.PhotoImage(data=b'P6 %d %d 255 ' % (W, H) + picture(state, level, self.back).tobytes(), format='PPM')
        self.configure(image=self.image)
