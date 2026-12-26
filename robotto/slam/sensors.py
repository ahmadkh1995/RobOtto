"""The hardware: a LiDAR, an inertial sensor (gyroscope, accelerometer and gravity), leg odometry and a depth camera.

This is the only part of the SLAM package that looks at the simulator. It turns the true state into
readings with the faults that real sensors have, and everything else works from those readings alone.
The true pose is offered separately, only for measuring how wrong the estimate is.
"""
import numpy as np

from .geometry import wrap, rz, ry

GYRO_BIAS, GYRO_NOISE = 0.008, 0.004          # rad/s: the largest constant error, and the noise
PITCH_NOISE = 0.004                           # rad
ACCEL_BIAS, ACCEL_NOISE = 0.05, 0.08          # m/s^2: the largest constant error, and the noise
LEG_SCALE, LEG_NOISE = 0.03, 0.08             # stride length wrong by a few percent, plus random slip
RANGE_NOISE, DROPOUT, STRAY = 0.02, 0.03, 0.003   # LiDAR: metres, share of lost and of false returns
MIN_RANGE = 0.3                                # closer than this the LiDAR cannot measure
DEPTH_NOISE = 0.004                           # depth camera: metres of noise per metre squared
SWEEP = 0.15                                  # seconds of LiDAR collected into one sweep
START_YAW = np.pi / 2                         # by convention the robot's first heading is "up" on its map


class Sensors:
    def __init__(self, pose, standing, seed=None):
        """pose: the true (x, y, z, yaw, pitch) at the start; standing: the base height on its feet"""
        self.rng = np.random.default_rng(seed)
        self.bias = self.rng.uniform(-GYRO_BIAS, GYRO_BIAS)
        self.accel_bias = self.rng.uniform(-ACCEL_BIAS, ACCEL_BIAS, 3)
        self.velocity = np.zeros(3)
        self.scale = 1 + self.rng.normal(0, LEG_SCALE)
        self.standing = standing
        self.origin, self.turn = np.array([pose[0], pose[1], 0.0]), START_YAW - pose[3]
        self.last = np.array(pose, float)
        self.t = 0.0
        self.odometry, self.points, self.since = [], [], 0.0

    def truth(self, pose):
        """the true pose written in map coordinates, for scoring only"""
        p = rz(self.turn) @ (np.array(pose[:3]) - self.origin)
        return np.array([p[0], p[1], p[2], wrap(pose[3] + self.turn)])

    def carried_off(self, pose):
        """the robot was picked up and put elsewhere: neither the legs nor the gyroscope noticed"""
        self.last, self.velocity = np.array(pose, float), np.zeros(3)

    def tick(self, dt, pose, hits):
        """pose: true (x, y, z, yaw, pitch) now; hits: [(where the rays started, where they ended)], in the room.
        Returns a packet of readings once a sweep is complete, else None."""
        pose = np.array(pose, float)
        rng, before = self.rng, self.last
        self.last, self.t = pose, self.t + dt
        move = rz(before[3]).T @ (pose[:3] - before[:3])
        root = np.sqrt(max(dt, 1e-4))
        gyro = wrap(pose[3] - before[3]) + self.bias * dt + rng.normal(0, GYRO_NOISE) * root
        velocity = (pose[:3] - before[:3]) / max(dt, 1e-6)           # what the accelerometer feels is the change of this
        change = rz(before[3]).T @ (velocity - self.velocity) + self.accel_bias * dt + rng.normal(0, ACCEL_NOISE, 3) * root
        self.velocity = velocity
        legs = None
        if max(pose[2], before[2]) < self.standing + 0.02:          # feet on the floor: the legs can measure
            far = np.linalg.norm(move[:2])
            legs = move[:2] * self.scale + rng.normal(0, LEG_NOISE * far + 1e-5, 2)
        self.odometry.append((dt, gyro, legs, pose[4] + rng.normal(0, PITCH_NOISE), change))
        self.since += dt

        base = rz(pose[3]) @ ry(pose[4])
        for origin, ends in hits:
            start = (origin - pose[:3]) @ base                       # the sensor, seen from the robot
            ray = (ends - pose[:3]) @ base - start
            far = np.linalg.norm(ray, axis=1)
            ray /= far[:, None]
            far = far + rng.normal(0, RANGE_NOISE, len(far))
            stray = rng.random(len(far)) < STRAY
            far[stray] *= rng.uniform(0.2, 1.0, stray.sum())
            keep = (rng.random(len(far)) > DROPOUT) & (far > MIN_RANGE)
            self.points.append(((start + ray * far[:, None])[keep], len(self.odometry) - 1, start))

        if self.since < SWEEP or not self.points:
            return None
        packet = dict(t=self.t, odometry=self.odometry,
                      points=np.vstack([p for p, _, _ in self.points]),
                      index=np.concatenate([np.full(len(p), k) for p, k, _ in self.points]),
                      lidar=self.points[-1][2], camera=None)
        self.odometry, self.points, self.since = [], [], 0.0
        return packet

    def camera(self, rgb, depth, position, rotation, pose):
        """a picture with depth, and where the camera sits on the robot (known from the neck's angle sensors)"""
        rng = self.rng
        z = depth[::2, ::2].astype(np.float32)
        z = z + rng.standard_normal(z.shape, dtype=np.float32) * DEPTH_NOISE * z * z
        z[rng.random(z.shape) < 0.01] = 0                            # pixels the sensor could not measure
        base = rz(pose[3]) @ ry(pose[4])
        turned = rz(rng.normal(0, 0.002)) @ base.T @ rotation
        return dict(rgb=rgb, depth=z, position=base.T @ (position - np.array(pose[:3])), rotation=turned, odometry=list(self.odometry),
                    pitch=pose[4] + rng.normal(0, PITCH_NOISE))
