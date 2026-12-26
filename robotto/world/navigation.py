"""Where the robot can walk, path finding and surfaces.

The obstacles here are the ones on the robot's own map (see ownmap.py), placed around it where it believes
they are. Only `surface`, used when something is put down, still asks the simulator.
"""
import heapq
import numpy as np
import mujoco

from .. import simulation
from ..config import STEP, WALK_MARGIN, PAD_MARGIN
from ..maths import UP
from ..simulation import m, d, ROBOT_GEOM


GRID = set()                                  # floor cells the robot can walk on
_blocks = dict(centre=np.zeros((0, 2)), half=np.zeros((0, 2)), tall=np.zeros(0, bool))


def set_map(centre, half, top, cells, known, stood=()):
    """the obstacles (boxes: centre, half size, height of the top), the floor cells seen to be empty, and the
    places the robot has been"""
    _blocks.update(centre=np.asarray(centre, float).reshape(-1, 2), half=np.asarray(half, float).reshape(-1, 2),
                   tall=np.asarray(top, float).reshape(-1) > 0.4)
    GRID.clear()
    for part in np.array_split(cells[known], max(len(cells) // 500, 1)):
        if not len(part):
            continue
        p = part * STEP
        ok = np.all(_distances(p) > _needed(WALK_MARGIN), axis=1)
        GRID.update(map(tuple, part[ok].tolist()))
    _keep_reachable(stood)


def _keep_reachable(stood):
    """drops floor that cannot be walked to from where the robot has been: from the air the LiDAR looks over
    the walls and sees floor beyond them"""
    todo = list({(int(round(x / STEP)), int(round(y / STEP))) for x, y in stood} & GRID)
    if not todo:
        return
    reached = set(todo)
    while todo:
        i, j = todo.pop()
        for n in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1), (i + 1, j + 1), (i - 1, j - 1), (i + 1, j - 1), (i - 1, j + 1)):
            if n in GRID and n not in reached:
                reached.add(n)
                todo.append(n)
    GRID.intersection_update(reached)


def _distances(p):
    """from each point to each obstacle"""
    gap = np.abs(np.atleast_2d(p)[:, None, :] - _blocks['centre'][None]) - _blocks['half'][None]
    return np.sqrt((np.maximum(gap, 0) ** 2).sum(2))


def _needed(margin):
    return np.where(_blocks['tall'], margin, min(margin, WALK_MARGIN))       # propellers can open over low things


def free(p, margin):
    return bool(np.all(_distances(p) > _needed(margin)))


def clear_line(a, b):
    return all(free(a + (b - a) * u, WALK_MARGIN - 0.03) for u in np.linspace(0, 1, int(np.linalg.norm(b - a) / 0.05) + 2))


def mapped(p, within=0.25):
    """whether p is next to floor that has been seen to be walkable: never step into what was never seen"""
    return any(np.hypot(i * STEP - p[0], j * STEP - p[1]) <= within for i, j in GRID)


def route(a, b):
    if not GRID or not mapped(b, 0.5):
        return None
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
    d_ = _distances(p)
    return float(d_.min()) if d_.size else 9.0


def cells():
    """the places of GRID, in metres"""
    return [np.array(c) * STEP for c in sorted(GRID)]


def random_pad(margin=PAD_MARGIN):
    """a random place on the known floor with this much room round it, or None"""
    spots = [p for p in cells() if free(p, margin)]
    return spots[simulation.rng.integers(len(spots))] if spots else None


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

