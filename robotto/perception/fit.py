"""Where exactly a known thing stands: its shape is moved and turned until it lies on the points that the
depth camera measured.

The robot knows what each kind of thing looks like (its shape, like a CAD model of it) but not where it
is. Only the pose is estimated here: x, y, z and the turn about the vertical.
"""
import numpy as np

SPACING = 0.008                                  # metres between the points laid over a shape


def surface(kind, size):
    """points on a basic shape and the outward direction at each, in the shape's own frame"""
    a, b, c = size
    ring = lambda r: np.linspace(0, 2 * np.pi, max(int(2 * np.pi * r / SPACING), 8), endpoint=False)
    line = lambda lo, hi: np.linspace(lo, hi, max(int((hi - lo) / SPACING), 1) + 1)
    P, N = [], []
    if kind == 'box':
        for axis in range(3):
            i, j = [k for k in range(3) if k != axis]
            u, v = np.meshgrid(line(-size[i], size[i]), line(-size[j], size[j]))
            for side in (-1, 1):
                p, n = np.zeros((u.size, 3)), np.zeros((u.size, 3))
                p[:, i], p[:, j], p[:, axis], n[:, axis] = u.ravel(), v.ravel(), side * size[axis], side
                P.append(p); N.append(n)
    elif kind in ('sphere', 'ellipsoid'):
        r = np.array([a, a, a] if kind == 'sphere' else [a, b, c])
        count = max(int(4 * np.pi * np.mean(r) ** 2 / SPACING ** 2), 30)
        k = np.arange(count) + 0.5
        z, turn = 1 - 2 * k / count, k * 2.39996
        unit = np.stack([np.sqrt(1 - z * z) * np.cos(turn), np.sqrt(1 - z * z) * np.sin(turn), z], 1)
        n = unit / r
        P.append(unit * r); N.append(n / np.linalg.norm(n, axis=1)[:, None])
    else:                                        # cylinder and capsule, along z; size is (radius, half length)
        t, z = np.meshgrid(ring(a), line(-b, b))
        out = np.stack([np.cos(t.ravel()), np.sin(t.ravel()), np.zeros(t.size)], 1)
        P.append(out * a + z.ravel()[:, None] * [0, 0, 1]); N.append(out)
        for side in (-1, 1):
            if kind == 'capsule':
                p, n = surface('sphere', (a, a, a))
                use = n[:, 2] * side > 0
                P.append(p[use] + [0, 0, side * b]); N.append(n[use])
            else:
                for r in line(0, a):
                    t = ring(r) if r > 0 else np.zeros(1)
                    P.append(np.stack([r * np.cos(t), r * np.sin(t), np.full(t.size, side * b)], 1))
                    N.append(np.tile([0, 0, side], (t.size, 1)))
    return np.vstack(P), np.vstack(N)


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def match(cloud, points, normals, eye, position, yaw, rounds):
    """slides the shape, at a fixed turn, onto the measured points; returns (how bad the fit is, position)"""
    R = rotation(yaw)
    turned, out = points @ R.T, normals @ R.T
    position = position.copy()
    for round_ in range(rounds + 1):
        seen = np.einsum('ij,ij->i', out, eye - (turned + position)) > 0       # the sides that face the camera
        shape, facing = turned[seen] + position, out[seen]
        d2 = (cloud ** 2).sum(1)[:, None] - 2 * cloud @ shape.T + (shape ** 2).sum(1)[None, :]
        near, back = d2.argmin(1), d2.argmin(0)
        there = np.sqrt(np.maximum(d2[np.arange(len(cloud)), near], 0))
        again = np.sqrt(np.maximum(d2[back, np.arange(len(shape))], 0))
        if round_ == rounds:
            return float(np.minimum(there, 0.03).mean() + 0.5 * np.minimum(again, 0.03).mean()), position
        # measured points pull the surface under them towards them; parts of the shape with nothing
        # measured near them pull the shape back over the points, so it cannot slide off a flat top
        use, n = there < 0.05, facing[near]
        A = (n[use, :, None] * n[use, None, :]).sum(0)
        g = (n[use] * np.einsum('ij,ij->i', cloud[use] - shape[near[use]], n[use])[:, None]).sum(0)
        close = again < 0.06
        weight = 0.3 * use.sum() / max(close.sum(), 1)
        A += weight * close.sum() * np.eye(3)
        g += weight * (cloud[back[close]] - shape[close]).sum(0)
        position += np.linalg.solve(A + 1e-6 * np.eye(3), g)


def fit(cloud, shape, eye, top):
    """cloud: measured points of one thing; shape: (points, normals) of its kind; eye: where the camera is;
    top: the height of the shape's highest point above its base. Returns (position of its base, yaw, misfit)."""
    rng = np.random.default_rng(0)
    if len(cloud) > 350:
        cloud = cloud[rng.choice(len(cloud), 350, replace=False)]
    points, normals = shape
    if len(points) > 1400:
        keep = rng.choice(len(points), 1400, replace=False)
        points, normals = points[keep], normals[keep]
    start = np.array([*np.median(cloud[:, :2], axis=0), np.percentile(cloud[:, 2], 97) - top])
    tries = [(*match(cloud, points, normals, eye, start, yaw, 6), yaw) for yaw in np.arange(24) * np.pi / 12]
    tries.sort(key=lambda t: t[0])
    best = tries[0]
    for bad, position, yaw in tries[:3]:
        for turn in np.radians([-5, 0, 5]):
            found = (*match(cloud, points, normals, eye, position, yaw + turn, 8), yaw + turn)
            if found[0] < best[0]:
                best = found
    return best[1], float(best[2]), best[0]
