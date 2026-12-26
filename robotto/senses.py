"""Runs the robot's senses: LiDAR and camera readings go to SLAM, and the behaviour gets the map back."""
from .perception.camera import camera_capture
from .perception.eyes import Eyes
from .perception.lidar import lidar_scan, scan
from .slam.detector import Detector
from .slam.feed import true_pose
from .world.ownmap import OwnMap

LOOK_EVERY = 0.3            # seconds between pictures for the recognition on the map


class Senses:
    def __init__(self, robot, feed, colour, depth):
        """colour, depth: the renderers of the head camera"""
        self.robot, self.feed, self.colour, self.depth = robot, feed, colour, depth
        self.since, self.eyes = LOOK_EVERY, None
        robot.use(self, OwnMap(feed))

    def readings(self):
        """a fresh picture, as the camera delivers it"""
        rgb, z, position, rotation = camera_capture(self.colour, self.depth)
        return rgb, self.feed.sensors.camera(rgb, z, position, rotation, true_pose())

    def locate(self, name, geoms, near):
        """look closely for one thing: (position, turn, misfit) or None"""
        if self.eyes is None:
            detector = getattr(self.feed.client, 'detector', None) or Detector()
            self.eyes = Eyes(detector, self.readings)
        x, y, z, heading = true_pose()[:4]          # (inside a command, st holds where it means to be)
        return self.eyes.locate(name, geoms, (x, y, z, heading), near)

    def step(self, dt, picture=True):
        lidar_scan(dt)
        self.feed.tick(dt, scan['new'])
        scan['new'] = []
        self.since += dt
        if picture and self.since >= LOOK_EVERY:
            self.since = 0.0
            self.feed.look(*camera_capture(self.colour, self.depth))
        self.feed.update(self.robot)
