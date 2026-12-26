"""The simulation's side of SLAM: collects the sensor readings, passes them on and hands back the results.

The true pose is read here only to measure the error that is shown next to the map; none of it is sent to
SLAM. (Like sensors.py, this file touches the simulator; the rest of the package does not.)
"""
import numpy as np

from ..simulation import st
from ..world.navigation import cells, free
from .geometry import wrap, rz
from .sensors import Sensors
from .worker import Client

EMPTY = dict(grid=np.zeros((1, 1), np.uint8), x0=0.0, y0=0.0, cell=0.08, area=0.0, travel=0.0, objects=[],
             robot=(0.0, 0.0, np.pi / 2), height=0.0, trail=[], reckoning=[], keyframes=[], loops=[], live=np.zeros((0, 2)),
             status='starting', share=1.0, t=0.0, sigma=0.0, seen=[], reckoned=(0.0, 0.0))


def true_pose():
    return (st['xy'][0], st['xy'][1], st['z'], st['heading'], st.get('pitch', 0.0))


class Feed:
    def __init__(self, standing, client=None):
        self.client = client or Client(standing)
        self.standing = standing
        self.sensors = Sensors(true_pose(), standing)
        self.start()

    def start(self):
        self.truths, self.true_trail, self.errors = {}, [], None
        self.was_lost, self.latest, self.anchor = False, None, None

    def reset(self, robot):
        """a new, empty map that begins where the robot is now"""
        if st['z'] > self.standing + 0.02:
            robot.tell('I can only start a new map while I stand on the floor.')
            return
        self.sensors = Sensors(true_pose(), self.standing)
        self.client.reset()
        robot.came_from.clear()                 # places on the old map
        robot.left_at.clear()
        self.start()

    def tick(self, dt, hits):
        packet = self.sensors.tick(dt, true_pose(), hits)
        if packet:
            self.client.send(packet)
            truth = self.sensors.truth(true_pose())
            self.truths[packet['t']] = truth
            if not self.true_trail or np.linalg.norm(truth[:2] - self.true_trail[-1]) > 0.05:
                self.true_trail = self.true_trail[-1500:] + [truth[:2].copy()]

    def look(self, rgb, depth, position, rotation):
        self.client.look(self.sensors.camera(rgb, depth, position, rotation, true_pose()))

    def update(self, robot):
        """takes in SLAM's newest results, and lets the robot say when it loses or finds itself"""
        if not self.client.poll():
            return
        data = self.latest = self.client.map
        truth = self.truths.get(data['t'])
        if truth is not None:
            x, y, yaw = data['robot']
            self.anchor = ((x, y, yaw), (float(truth[0]), float(truth[1]), float(truth[3])))
            self.errors = dict(position=float(np.hypot(x - truth[0], y - truth[1])), heading=float(abs(wrap(yaw - truth[3]))),
                               odometry=float(np.hypot(data['reckoned'][0] - truth[0], data['reckoned'][1] - truth[1])),
                               true=(float(truth[0]), float(truth[1]), float(truth[3])))
            for t in [t for t in self.truths if t < data['t']]:
                del self.truths[t]
        if data['status'] == 'lost' and not self.was_lost:
            self.was_lost = True
            robot.tell('I have lost track of where I am. I am looking for a place that I know.')
        elif data['status'] == 'tracking' and self.was_lost:
            self.was_lost = False
            robot.tell('I know where I am again.')

    # A point of the map is used relative to the robot: "so far ahead and so far to the left of where I
    # believe I am". The simulator moves the body in the room's coordinates, so that offset is laid off from
    # where the body really is. Whatever is wrong in the estimate is then wrong in the movement too.
    def to_room(self, points):
        """map coordinates (n x 2) -> the room, through the robot's own estimate"""
        (x, y, yaw), (tx, ty, tyaw) = self.anchor
        rel = (np.atleast_2d(points) - (x, y)) @ rz(yaw)[:2, :2]
        true = rel @ rz(tyaw)[:2, :2].T + (tx, ty)
        return true @ rz(self.sensors.turn)[:2, :2] + self.sensors.origin[:2]

    def to_map(self, points):
        (x, y, yaw), (tx, ty, tyaw) = self.anchor
        true = (np.atleast_2d(points) - self.sensors.origin[:2]) @ rz(self.sensors.turn)[:2, :2].T
        rel = (true - (tx, ty)) @ rz(tyaw)[:2, :2]
        return rel @ rz(yaw)[:2, :2].T + (x, y)

    def map(self):
        """what the Map tab draws"""
        data = dict(self.latest or EMPTY)
        data['errors'] = self.errors
        data['true_trail'] = [(float(p[0]), float(p[1])) for p in self.true_trail]
        data['problem'] = self.client.problem if not self.client.process.is_alive() else None
        return data

    def position(self):
        """(x, y, height) as the robot believes, and whether it is sure"""
        data = self.latest or EMPTY
        return data['robot'][0], data['robot'][1], data['height'], data['status']

    def picture(self, rgb):
        """the recognition picture; the plain camera picture until the first one has arrived"""
        if self.client.picture:
            return self.client.picture
        note = 'Object recognition is not available' if self.client.problem else 'Starting the object recognition ...'
        return rgb[:352].copy(), [], note

    def names(self):
        """for "what do you see": the things in the latest recognised picture"""
        out = list(dict.fromkeys(self.client.seen))[:8]
        return [('an ' if n[0] in 'aeiou' else 'a ') + n for n in out]

    def move_robot(self, robot):
        """a test of SLAM: put the robot somewhere else without telling it"""
        if robot.current or robot.actions or robot.air or robot.carried:
            robot.tell('I can only be moved while I stand still with empty hands.')
            return
        rng = np.random.default_rng()
        spots = [p for p in cells() if free(p, 0.5) and 1.0 < np.linalg.norm(p - st['xy']) < 3.5]
        if not spots:
            robot.tell('I have to see more of the room first.')
            return
        spot = spots[rng.integers(len(spots))]
        st.update(xy=spot, heading=float(rng.uniform(-np.pi, np.pi)))
        robot.pose_after_move()
        self.sensors.carried_off(true_pose())
        robot.tell('Test: I have been picked up and put somewhere else.')

    def close(self):
        self.client.close()
