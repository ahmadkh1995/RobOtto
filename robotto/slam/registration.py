"""Scan matching: finds the pose at which a sweep fits the map, starting from the odometry's guess.

It minimises, together, the distances of the points from the surfaces in the map (robust against the odd
wrong one) and the disagreement with the guess, weighted by how far the guess can be trusted. Where the
surroundings say nothing - along a bare wall, say - the guess therefore decides.
"""
import numpy as np

from .geometry import rz, wrap

SIGMA = 0.03                                  # metres a point normally lies from its surface


def select(points, height, most=1400):
    """fewer floor points (they only fix the height) and a fair share of everything standing on it"""
    floor = points[:, 2] + height < 0.04
    rng = np.random.default_rng(len(points))
    out = []
    for part, limit in ((points[floor], most // 5), (points[~floor], most)):
        out.append(part if len(part) <= limit else part[rng.choice(len(part), limit, replace=False)])
    return np.vstack(out)


def align(points, vmap, guess, trust=None, iterations=15, reach=0.3):
    """points: in the robot's frame; guess: pose; trust: variances of the guess (None: no guess to respect).
    Returns (pose, share of points that fit, their typical distance, how firmly each direction is held)."""
    pose = guess.copy()
    weight_scale = min(1.0, 250.0 / max(len(points), 1))           # neighbouring points are not independent
    prior = None if trust is None else np.diag(1.0 / np.maximum(trust, 1e-6))
    H = np.zeros((4, 4))
    for it in range(iterations):
        R = rz(pose[3])
        turned = points @ R.T
        world = turned + pose[:3]
        at, dist = vmap.match(world)
        gate = max(reach * 0.75 ** it, 0.12)
        near = dist < gate
        flat = near & vmap.flat[at]
        rough = near & ~vmap.flat[at]
        lever = np.stack([-turned[:, 1], turned[:, 0], np.zeros(len(points))], 1)      # how a turn moves each point

        n = vmap.normal[at[flat]]
        r = np.einsum('ij,ij->i', n, world[flat] - vmap.mean[at[flat]])
        J = np.concatenate([n, np.einsum('ij,ij->i', n, lever[flat])[:, None]], 1)
        w = np.minimum(1.0, SIGMA / np.maximum(np.abs(r), 1e-9)) * (np.abs(r) < 4 * SIGMA) / SIGMA ** 2
        H = (J * w[:, None]).T @ J
        g = (J * w[:, None]).T @ r

        rv = world[rough] - vmap.mean[at[rough]]                   # thin things (chair legs): pull to the average
        Jv = np.zeros((rough.sum(), 3, 4))
        Jv[:, 0, 0] = Jv[:, 1, 1] = Jv[:, 2, 2] = 1
        Jv[:, :, 3] = lever[rough]
        wv = 0.12 * np.minimum(1.0, SIGMA / np.maximum(np.linalg.norm(rv, axis=1), 1e-9)) / SIGMA ** 2
        H += np.einsum('nki,n,nkj->ij', Jv, wv, Jv)
        g += np.einsum('nki,n,nk->i', Jv, wv, rv)
        H *= weight_scale
        g *= weight_scale

        total, grad = H.copy(), g.copy()
        if prior is not None:
            off = pose - guess
            off[3] = wrap(off[3])
            total += prior
            grad += prior @ off
        step = -np.linalg.solve(total + 1e-3 * np.eye(4), grad)
        pose[:3] += step[:3]
        pose[3] = wrap(pose[3] + step[3])
        if it > 4 and np.abs(step).max() < 3e-4:
            break

    world = points @ rz(pose[3]).T + pose[:3]
    at, dist = vmap.match(world)
    r = np.where(vmap.flat[at], np.abs(np.einsum('ij,ij->i', vmap.normal[at], world - vmap.mean[at])), dist)
    standing = world[:, 2] > 0.06                                   # the floor fits anywhere, so it does not count
    ok = (dist < 0.2) & (r < 0.07)
    share = float(ok[standing].mean()) if standing.sum() > 30 else float(ok.mean())
    error = float(np.sqrt(np.mean(r[ok] ** 2))) if ok.any() else 1.0
    return pose, share, error, H
