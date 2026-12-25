"""Map of the floor, path finding and surfaces."""
import heapq
import numpy as np
import mujoco

from .. import simulation
from ..config import ROOM, STEP, WALK_MARGIN, PAD_MARGIN
from ..maths import UP
from ..simulation import m, d, ROBOT_GEOM
from .objects import THINGS


BLOCKS = []                                   # (centre, half size, top) of everything standing in the room
GRID = set()                                  # floor cells the robot can walk on


def rebuild_map(skip=()):
    """where the robot can stand, after things have been moved"""
    BLOCKS[:] = []
    for t in THINGS:
        if t in skip:
            continue
        for g in t.geoms:
            R = d.geom_xmat[g].reshape(3, 3)
            c = d.geom_xpos[g] + R @ m.geom_aabb[g, :3]
            h = np.abs(R) @ m.geom_aabb[g, 3:]
            BLOCKS.append((c[:2].copy(), h[:2].copy(), c[2] + h[2]))
    nx, ny = (ROOM / STEP).astype(int)
    GRID.clear()
    GRID.update((i, j) for i in range(-nx, nx + 1) for j in range(-ny, ny + 1) if free(np.array([i, j]) * STEP, WALK_MARGIN))


def free(p, margin):
    if np.any(np.abs(p) > ROOM - margin):
        return False
    return all(np.linalg.norm(np.maximum(np.abs(p - c) - h, 0)) > (margin if top > 0.4 else min(margin, WALK_MARGIN))
               for c, h, top in BLOCKS)


def clear_line(a, b):
    return all(free(a + (b - a) * u, WALK_MARGIN - 0.03) for u in np.linspace(0, 1, int(np.linalg.norm(b - a) / 0.05) + 2))


def route(a, b):
    near = lambda p: min(GRID, key=lambda c: np.linalg.norm(np.array(c) * STEP - p))
    s, g = near(a), near(b)
    todo, best, came = [(0, s)], {s: 0}, {}
    while todo:
        _, c = heapq.heappop(todo)
        if c == g:
            break
        for dx, dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
            n = (c[0] + dx, c[1] + dy)
            cost = best[c] + np.hypot(dx, dy)
            if n in GRID and cost < best.get(n, 1e9):
                best[n], came[n] = cost, c
                heapq.heappush(todo, (cost + np.hypot(n[0]-g[0], n[1]-g[1]), n))
    if g not in best:
        return None
    cells = [g]
    while cells[-1] != s:
        cells.append(came[cells[-1]])
    pts = [a] + [np.array(c) * STEP for c in cells[::-1]] + [b]
    short, i = [pts[0]], 0
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1 and not clear_line(pts[i], pts[j]):
            j -= 1
        short.append(pts[j]); i = j
    pts = np.array(short)
    dense = [pts[0]]                          # round off the corners
    for p, q in zip(pts[:-1], pts[1:]):
        n = int(np.linalg.norm(q - p) / 0.04) + 1
        dense += [p + (q - p) * u for u in np.linspace(0, 1, n + 1)[1:]]
    dense = np.array(dense)
    for _ in range(60):
        dense[1:-1] = 0.5 * dense[1:-1] + 0.25 * (dense[:-2] + dense[2:])
    return dense


def clearance(p):
    c = np.array([b[0] for b in BLOCKS]); h = np.array([b[1] for b in BLOCKS])
    return min(np.linalg.norm(np.maximum(np.abs(p - c) - h, 0), axis=1).min(), (ROOM - np.abs(p)).min())


def random_pad(margin=PAD_MARGIN):
    while True:
        p = simulation.rng.uniform(-ROOM, ROOM)
        if free(p, margin):
            return p


def surface(xy, ignore):
    """height and body of whatever is under the point, not counting the robot and what it carries"""
    start = np.array([xy[0], xy[1], 1.6])
    gid = np.zeros(1, dtype=np.int32)
    for _ in range(80):
        r = mujoco.mj_ray(m, d, start, -UP, None, 1, -1, gid)
        if r < 0:
            break
        g = gid[0]
        if not ROBOT_GEOM[g] and m.geom_bodyid[g] not in ignore:
            return start[2] - r, m.geom_bodyid[g]
        start = start - (r + 0.002) * UP
    return 0.0, 0


rebuild_map()
