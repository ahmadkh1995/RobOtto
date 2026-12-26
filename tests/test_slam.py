"""SLAM: tracks the robot from sensor readings alone, finds it again after it has been moved, and keeps
away from the simulator. No window or rendering is needed."""
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools'))
import numpy as np
import pytest

from evaluate_slam import Rig
from robotto.config import STAND_Z
from robotto.perception.lidar import lidar_scan, scan
from robotto.slam.feed import true_pose
from robotto.slam.geometry import compose, between
from robotto.slam.posegraph import PoseGraph
from robotto.slam.worker import Client

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_slam_never_sees_the_simulator():
    """only sensors.py and feed.py may read it; nothing the SLAM process loads can reach it"""
    code = ('import sys, robotto.slam.worker; '
            'bad = [n for n in sys.modules if n == "mujoco" or n.startswith(("robotto.simulation", "robotto.perception", "robotto.world"))]; '
            'print(bad); sys.exit(bool(bad))')
    done = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


def test_pose_graph_spreads_a_loop_correction():
    step = np.array([1.0, 0.0, 0.0, np.pi / 2])                     # round a square
    poses = [np.zeros(4)]
    for _ in range(4):
        poses.append(compose(poses[-1], step))
    drifted = [np.zeros(4)]
    for _ in range(4):
        drifted.append(compose(drifted[-1], step + [0.03, 0.02, 0, 0.02]))
    graph = PoseGraph()
    for i in range(4):
        graph.add(i, i + 1, between(drifted[i], drifted[i + 1]), 0.05, 0.02, 0.03)
    graph.add(0, 4, between(poses[0], poses[4]), 0.01, 0.01, 0.005, loop=True)
    fixed = np.array(drifted)
    graph.optimise(fixed, {})
    before = np.linalg.norm(drifted[4][:2] - poses[4][:2])
    assert np.linalg.norm(fixed[4][:2] - poses[4][:2]) < before / 5


@pytest.fixture(scope='module')
def toured():
    rig = Rig(seed=1)
    rig.wait(2)
    for command in ['walk to the table', 'walk to the sofa', 'walk to the tv']:
        rig.do(command)
    return rig


def test_tracks_while_walking(toured):
    errors = np.array(toured.errors)
    assert toured.slam.status == 'tracking'
    assert np.sqrt((errors[:, 0] ** 2).mean()) < 0.03, toured.summary()
    assert errors[:, 0].max() < 0.10, toured.summary()
    assert np.degrees(errors[:, 1].max()) < 3, toured.summary()


def test_finds_itself_after_being_moved(toured):
    toured.carry_off((0.3, 0.4), -1.6)
    toured.wait(3)
    seen_lost = toured.slam.status != 'tracking'
    for _ in range(3):
        toured.wait(4)
        if toured.slam.status == 'tracking' and toured.error()[0] < 0.1:
            break
        toured.do('turn left')
    assert seen_lost, 'did not notice that it had been moved'
    assert toured.slam.status == 'tracking'
    assert toured.error()[0] < 0.08 and np.degrees(toured.error()[1]) < 3


def test_worker_process_answers():
    """the separate process: sensor readings go in, a map comes out"""
    client = Client(STAND_Z)
    try:
        rig = Rig(seed=2)
        for _ in range(40):
            rig.robot.step(1 / 20)
            lidar_scan(1 / 20)
            packet = rig.sensors.tick(1 / 20, true_pose(), scan['new'])
            scan['new'] = []
            if packet:
                client.send(packet)
        until = time.time() + 60
        while time.time() < until and not (client.poll() and client.map['status'] == 'tracking'):
            time.sleep(0.05)
        assert client.map is not None and client.map['status'] == 'tracking', client.problem
        assert client.map['area'] > 10
    finally:
        client.close()
