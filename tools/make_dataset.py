"""Renders training pictures for the object recognition network: the robot looks at the room from
random places, after the furniture, the objects, the lighting and the colours have been shuffled.

    python tools/make_dataset.py 8000 data/train.npz
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import mujoco

from robotto.behaviour.robot import Robot
from robotto.config import STAND_Z, HEAD_DOWN
from robotto.simulation import m, d, st, apply, qadr
from robotto.slam.detector import CLASSES, HEIGHT, WIDTH

OBJECTS = [b for b in range(m.nbody) if m.body(b).name.startswith('obj:')]
LABEL = {b: CLASSES.index(m.body(b).name.split(':')[1]) for b in OBJECTS}
GEOM_LABEL = np.zeros(m.ngeom + 1, np.uint8)
for g in range(m.ngeom):
    GEOM_LABEL[g] = LABEL.get(m.geom_bodyid[g], 0)

# things that normally rest on another thing
PARENT = {b: 'obj:table:1' for b in OBJECTS if m.body(b).name.endswith(':table')}
PARENT.update({m.body(n).id: p for n, p in (('obj:pillow:1', 'obj:sofa:1'), ('obj:clock:1', 'obj:stool:1'),
                                              ('obj:vase:1', 'obj:cabinet:1'), ('obj:tv:1', 'obj:tv stand:1'))})
rng = np.random.default_rng(int(os.environ.get('SEED', 1)))
mujoco.mj_forward(m, d)
BASE_POS = {b: d.xpos[b].copy() for b in OBJECTS}
BASE_QUAT = {b: d.xquat[b].copy() for b in OBJECTS}
BASE_RGBA, BASE_MAT = m.geom_rgba.copy(), m.mat_rgba.copy()
BASE_LIGHT = m.light_diffuse.copy(), m.vis.headlight.ambient.copy(), m.vis.headlight.diffuse.copy()


def yaw_quat(a):
    return np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)])


def set_pose(b, pos, quat):
    k = m.body_mocapid[b]
    if k >= 0:
        d.mocap_pos[k], d.mocap_quat[k] = pos, quat
    else:
        m.body_pos[b], m.body_quat[b] = pos, quat


def shuffle_room():
    mode = rng.random()                      # keep the layout, nudge it, or throw everything around
    placed = []
    new = {}
    for b in sorted(OBJECTS, key=lambda b: b in PARENT):
        pos, quat = BASE_POS[b].copy(), BASE_QUAT[b].copy()
        turn = 0.0
        if b in PARENT and rng.random() < (0.9 if mode < 0.7 else 0.7):
            p = m.body(PARENT[b]).id
            ppos, pturn = new[p]
            rel = pos - BASE_POS[p]
            if PARENT[b] == 'obj:table:1' and rng.random() < 0.7:                 # a different spot on the table
                rel[:2] = rng.uniform((-0.5, -0.28), (0.5, 0.28))
            c, s = np.cos(pturn), np.sin(pturn)
            pos = ppos + np.array([c * rel[0] - s * rel[1], s * rel[0] + c * rel[1], rel[2]])
            turn = pturn + (rng.uniform(-np.pi, np.pi) if PARENT[b] == 'obj:table:1' else rng.normal(0, 0.1))
        else:
            if mode < 0.25:
                turn = 0.0
            elif mode < 0.55:
                pos[:2] += rng.normal(0, 0.25, 2); turn = rng.normal(0, 0.6)
            else:
                for _ in range(40):
                    xy = rng.uniform((-3.1, -2.5), (3.1, 2.5))
                    if all(np.linalg.norm(xy - q) > 0.6 for q in placed):
                        break
                pos[:2], turn = xy, rng.uniform(-np.pi, np.pi)
            if b in PARENT:
                pos[2] = 0.0 if PARENT[b] != 'obj:table:1' else 0.0
        placed.append(pos[:2].copy())
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, yaw_quat(turn), quat)
        set_pose(b, pos, q)
        new[b] = (pos, turn)

    m.geom_rgba[:] = BASE_RGBA
    m.mat_rgba[:] = BASE_MAT
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == 0:                                  # floor and walls: any shade
            m.geom_rgba[g, :3] = np.clip(BASE_RGBA[g, :3] * rng.uniform(0.6, 1.35) + rng.normal(0, 0.04, 3), 0, 1)
        elif GEOM_LABEL[g]:
            m.geom_rgba[g, :3] = np.clip(BASE_RGBA[g, :3] * rng.uniform(0.85, 1.12) + rng.normal(0, 0.02, 3), 0, 1)
    light = rng.uniform(0.6, 1.3)
    m.light_diffuse[:] = BASE_LIGHT[0] * light
    m.vis.headlight.ambient[:] = BASE_LIGHT[1] * rng.uniform(0.7, 1.3)
    m.vis.headlight.diffuse[:] = BASE_LIGHT[2] * light
    return new


def viewpoint(robot, new):
    """stand or hover somewhere and look, usually towards one of the objects"""
    flying = rng.random() < 0.15
    target = new[OBJECTS[rng.integers(len(OBJECTS))]][0][:2]
    if rng.random() < 0.25:
        target = new[m.body('obj:table:1').id][0][:2]
    far = rng.uniform(0.35, 3.0) if not flying else rng.uniform(0.3, 2.5)
    side = rng.uniform(-np.pi, np.pi)
    xy = np.clip(target + far * np.array([np.cos(side), np.sin(side)]), (-3.2, -2.6), (3.2, 2.6))
    heading = np.arctan2(*(target - xy)[::-1]) + rng.normal(0, 0.35)
    if rng.random() < 0.1:
        heading = rng.uniform(-np.pi, np.pi)
    st.update(xy=xy, heading=heading, z=rng.uniform(1.55, 2.3) if flying else STAND_Z + rng.normal(0, 0.005),
              neck=rng.normal(0, 0.25), pitch=0.0)
    apply(); robot.pose()
    d.qpos[qadr('neck_pitch')] = HEAD_DOWN + rng.normal(0, 0.05)
    mujoco.mj_forward(m, d)


def main(count, out):
    robot = Robot()
    m.vis.quality.shadowsize = 1024                        # soft enough, and far quicker to render
    colour, seg = mujoco.Renderer(m, 181, 320), mujoco.Renderer(m, 181, 320)
    seg.enable_segmentation_rendering()
    images = np.zeros((count, HEIGHT, WIDTH, 3), np.uint8)
    labels = np.zeros((count, HEIGHT // 2, WIDTH // 2), np.uint8)
    n, t = 0, time.time()
    while n < count:
        if n % 4 == 0:
            new = shuffle_room()
        viewpoint(robot, new)
        colour.update_scene(d, camera='realsense')
        seg.update_scene(d, camera='realsense')
        s = seg.render()
        geom = np.where(s[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), s[..., 0], m.ngeom)
        geom = np.where(geom < 0, m.ngeom, geom)
        images[n] = colour.render()[:HEIGHT]
        labels[n] = GEOM_LABEL[geom][:HEIGHT:2, ::2]
        n += 1
        if n % 500 == 0:
            print(n, f'{time.time() - t:.0f}s', flush=True)
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    np.savez(out, images=images, labels=labels)


if __name__ == '__main__':
    main(int(sys.argv[1]), sys.argv[2])
