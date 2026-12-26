"""Paths and tuning numbers. Lengths are in metres, angles in radians."""
import os
import numpy as np


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, 'assets')
SCENE = os.path.join(ASSETS, 'scene.xml')
ARMS = os.path.join(ASSETS, 'arms.json')


# walking
SPEED, TURN_SPEED, CROUCH = 0.16, 0.55, 0.015
STAND_Z = 0.506 - CROUCH
STEP_DS, STEP_SS = 0.1, 0.32                  # time with both feet down and with one foot swinging, per step
STEP_LIFT = 0.035                             # how high a swinging foot is lifted
FOOT_APART = 0.09                             # each foot's distance from the middle line


CARRY_ROOM = 0.45                             # free room wanted around it before it turns with something in hand
HEAD_DOWN = 0.2                               # the head looks down 11 degrees, so the camera sees nearby things


SHOVE = 5.0                                   # the push of the balance test, in newton seconds

# what the things weigh, in kg (for the balance, while they are carried)
WEIGHTS = dict(banana=0.15, apple=0.18, orange=0.2, cup=0.3, bottle=0.5, phone=0.2, book=0.5, bowl=0.35,
               laptop=1.2, ball=0.35, pillow=0.5, shoe=0.35, vase=0.8, clock=0.4, bag=0.6)


# flying
SPIN = 26.0                                   # propeller speed on screen, rad/s
FLY = dict(arm1_swivel=-0.6109, arm1_fold=-1.3753, arm2_swivel=0.6109, arm2_fold=-1.3753,
           arm3_swivel=1.9722, arm3_fold=-1.2008, arm4_swivel=-1.9722, arm4_fold=-1.2008)


# the room, and the room the robot needs to walk or to open its propellers
ROOM = np.array([3.47, 2.87])
STEP, WALK_MARGIN, PAD_MARGIN = 0.1, 0.42, 0.75


# physics of the hands and the things that obey it
PHYSICS_DT = 0.002                            # seconds per step
THING_FRICTION = 0.9                          # of everything that can be picked up
FINGER_STRENGTH = 0.8                         # largest torque of a finger motor, Nm
SQUEEZE = 0.025                               # how far each of two hands presses in after closing, m
WEAK_STRENGTH = 0.012                         # a grip too weak to carry the banana


# head camera
CW, CH = 640, 362
DEPTH_MAX = 4.0
