"""Smooth-edged shapes drawn straight into a picture (Tk's own canvas cannot smooth edges).

Each shape is described by the distance from every pixel to its outline; the last pixel is blended.
"""
import numpy as np


class Picture:
    def __init__(self, pixels):
        self.p = pixels.astype(np.float32)
        self.h, self.w = pixels.shape[:2]

    def area(self, x0, y0, x1, y1):
        """the part of the picture inside these limits, with the position of each of its pixels"""
        a, b = max(int(x0), 0), max(int(y0), 0)
        c, d = min(int(x1) + 2, self.w), min(int(y1) + 2, self.h)
        if a >= c or b >= d:
            return None
        y, x = np.mgrid[b:d, a:c].astype(np.float32) + 0.5
        return self.p[b:d, a:c], x, y

    @staticmethod
    def paint(part, distance, colour, alpha):
        a = np.clip(0.5 - distance, 0, 1)[..., None] * alpha
        part += (np.array(colour, np.float32) - part) * a

    def box(self, x0, y0, x1, y1, radius, fill=None, alpha=1.0, edge=None, width=1.5, edge_alpha=1.0):
        got = self.area(x0 - width, y0 - width, x1 + width, y1 + width)
        if got is None:
            return
        part, x, y = got
        radius = min(radius, (x1 - x0) / 2, (y1 - y0) / 2)
        qx = np.abs(x - (x0 + x1) / 2) - (x1 - x0) / 2 + radius
        qy = np.abs(y - (y0 + y1) / 2) - (y1 - y0) / 2 + radius
        dist = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - radius
        if fill is not None:
            self.paint(part, dist, fill, alpha)
        if edge is not None:
            self.paint(part, np.abs(dist) - width / 2, edge, edge_alpha)

    def circle(self, cx, cy, r, fill=None, alpha=1.0, edge=None, width=1.5):
        self.box(cx - r, cy - r, cx + r, cy + r, r, fill, alpha, edge, width)

    def line(self, points, colour, width=2.0, alpha=1.0):
        for (x0, y0), (x1, y1) in zip(points[:-1], points[1:]):
            got = self.area(min(x0, x1) - width, min(y0, y1) - width, max(x0, x1) + width, max(y0, y1) + width)
            if got is None:
                continue
            part, x, y = got
            ax, ay = x1 - x0, y1 - y0
            t = np.clip(((x - x0) * ax + (y - y0) * ay) / max(ax * ax + ay * ay, 1e-6), 0, 1)
            self.paint(part, np.hypot(x - x0 - t * ax, y - y0 - t * ay) - width / 2, colour, alpha)

    def polygon(self, points, colour, alpha=1.0):
        """a convex shape"""
        pts = np.array(points, np.float32)
        got = self.area(*pts.min(0), *pts.max(0))
        if got is None:
            return
        part, x, y = got
        (ax, ay), (bx, by) = pts[1] - pts[0], pts[2] - pts[1]
        turn = np.sign(ax * by - ay * bx)
        dist = np.full(x.shape, -1e9, np.float32)
        for a, b in zip(pts, np.roll(pts, -1, axis=0)):
            nx, ny = (b - a)[1] * turn, -(b - a)[0] * turn
            dist = np.maximum(dist, ((x - a[0]) * nx + (y - a[1]) * ny) / max(np.hypot(nx, ny), 1e-6))
        self.paint(part, dist, colour, alpha)

    def pixels(self):
        return np.clip(self.p + 0.5, 0, 255).astype(np.uint8)
