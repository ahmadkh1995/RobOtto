"""Paths and tuning numbers. Lengths are in metres, angles in radians."""
import os
import numpy as np


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, 'assets')
SCENE = os.path.join(ASSETS, 'scene.xml')
ARMS = os.path.join(ASSETS, 'arms.json')


# walking
SPEED, CYCLE, SWING, LIFT, CROUCH, SWAY = 0.16, 1.0, 0.38, 0.04, 0.015, 0.018
STAND_Z = 0.506 - CROUCH


HEAD_DOWN = 0.2                               # the head looks down 11 degrees, so the camera sees nearby things


# flying
SPIN = 26.0                                   # propeller speed on screen, rad/s
FLY = dict(arm1_swivel=-0.6109, arm1_fold=-1.3753, arm2_swivel=0.6109, arm2_fold=-1.3753,
           arm3_swivel=1.9722, arm3_fold=-1.2008, arm4_swivel=-1.9722, arm4_fold=-1.2008)


# the room, and the room the robot needs to walk or to open its propellers
ROOM = np.array([3.47, 2.87])
STEP, WALK_MARGIN, PAD_MARGIN = 0.1, 0.42, 0.75


# head camera
CW, CH = 640, 362
DEPTH_MAX = 4.0
