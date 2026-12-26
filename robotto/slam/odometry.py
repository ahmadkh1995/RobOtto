"""Guesses the movement between two LiDAR sweeps from the gyroscope, the legs and the accelerometer.

In the air the legs measure nothing, so the accelerometer is added up into a velocity, which drifts
until the LiDAR corrects it.
"""
import numpy as np

from .geometry import rz, wrap


class Odometry:
    def __init__(self):
        self.bias = 0.0                        # the gyroscope's constant error, learned while standing still
        self.still, self.turned = 0.0, 0.0
        self.velocity = np.zeros(3)

    def predict(self, pose, readings, standing):
        """returns the pose after each reading, and how much uncertainty was added (variances of x, y, z, yaw)"""
        pose = pose.copy()
        track, grown = [], np.zeros(4)
        for dt, gyro, legs, _, change in readings:
            yaw_step = gyro - self.bias * dt
            if legs is not None:
                self.velocity = np.zeros(3)
                far = float(np.linalg.norm(legs))
                pose[:2] += (rz(pose[3] + yaw_step / 2) @ np.array([legs[0], legs[1], 0.0]))[:2]
                pose[2] = standing
                grown[:2] += (0.08 * far + 0.002 * np.sqrt(dt)) ** 2 + (0.04 * far) ** 2
                grown[2] += 1e-6
                if far < 2e-4 and dt > 0 and abs(gyro / dt) < 0.06:         # standing still: the gyroscope should read nothing
                    self.still, self.turned = self.still + dt, self.turned + gyro
                    if self.still > 1.0:
                        self.bias += 0.5 * (self.turned / self.still - self.bias)
                        self.still, self.turned = 0.0, 0.0
                else:
                    self.still, self.turned = 0.0, 0.0
            else:
                self.velocity = np.clip(self.velocity + rz(pose[3]) @ change, -1.5, 1.5)
                pose[:3] += self.velocity * dt
                grown[:3] += (0.2 * dt) ** 2 + (0.03 * np.sqrt(dt)) ** 2
            pose[3] = wrap(pose[3] + yaw_step)
            grown[3] += (0.006 ** 2) * dt + (0.02 * yaw_step) ** 2
            track.append(pose.copy())
        return track, grown
