# RobOtto

> Built on 25 and 26 December 2026. The Git history was reorganised by feature afterwards.

A walking and flying robot with two octopus-style arms. It is designed in Autodesk Fusion and driven by voice in a MuJoCo living room.

<p><img src="docs/images/control_centre.png" alt="The control centre window with camera, depth, segmentation, LiDAR and touch panels, the conversation and command buttons"></p>

Two windows open. MuJoCo shows the room and the robot. The **control centre** (above) shows what the robot senses, what it is doing, and the conversation with it, where you can type or click commands. The microphone symbol next to Send lights up while you are talking; click it to mute or unmute.

Its **Map** tab fills in as the robot moves: the LiDAR draws walls, furniture and free floor on a grid, and the labelled camera picture adds each object's name and approximate position. The view rescales as the known area grows. The robot's own position comes from the simulator, so this is mapping without SLAM.

<p><img src="docs/images/control_centre_map.png" alt="The Map tab: a grid map of the room with labelled objects, the path the robot walked and a list of object positions"></p>

## What it can do

- **Listen and answer:** "walk to the table and pick up the banana", "fly to the sofa", "what do you see", "stop".
- **Walk** around furniture on two legs, **unfold** four propeller arms, **fly** and **land**.
- **Handle objects** with two bendable arms and three-finger hands, also while flying.
- **Sense** with a head depth camera, a labelled (segmented) view and a 3D LiDAR.

## The design (Autodesk Fusion)

<table>
<tr>
<td align="center" width="33%"><img src="docs/images/cad_front.png" alt="Front"><br><sub>Front</sub></td>
<td align="center" width="33%"><img src="docs/images/cad_three_quarter.png" alt="Three-quarter"><br><sub>Three-quarter</sub></td>
<td align="center" width="33%"><img src="docs/images/cad_side.png" alt="Side"><br><sub>Side</sub></td>
</tr>
<tr>
<td align="center" width="33%"><img src="docs/images/cad_back.png" alt="Back with battery pack"><br><sub>Back with battery pack</sub></td>
<td align="center" width="33%"><img src="docs/images/cad_back_quarter.png" alt="Rear three-quarter"><br><sub>Rear three-quarter</sub></td>
<td align="center" width="33%"><img src="docs/images/cad_head.png" alt="Head and hands"><br><sub>Head and hands</sub></td>
</tr>
</table>

The full model is in [`cad/robotto.f3d`](cad/robotto.f3d).

## How it moves

<p align="center"><img src="docs/images/robot_motion.gif" alt="The robot walking, moving its octopus arms, then unfolding, spinning and folding its propellers" width="520"></p>

## The simulation (MuJoCo)

<table>
<tr>
<td align="center" width="50%"><img src="docs/images/sim_room.png" alt="The room"><br><sub>The room</sub></td>
<td align="center" width="50%"><img src="docs/images/sim_walking.png" alt="Walking to the table"><br><sub>Walking to the table</sub></td>
</tr>
<tr>
<td align="center" width="50%"><img src="docs/images/sim_reaching.png" alt="Reaching for the banana"><br><sub>Reaching for the banana</sub></td>
<td align="center" width="50%"><img src="docs/images/sim_holding.png" alt="Holding it"><br><sub>Holding it</sub></td>
</tr>
<tr>
<td align="center" width="50%"><img src="docs/images/sim_flying.png" alt="Hovering with the banana"><br><sub>Hovering with the banana</sub></td>
<td align="center" width="50%"><img src="docs/images/sim_flying_over.png" alt="Flying across the room"><br><sub>Flying across the room</sub></td>
</tr>
</table>

<p align="center"><img src="docs/images/sim_two_hands.png" alt="Carrying a book with both hands" width="70%"><br><sub>Carrying a book with both hands</sub></p>

## Quick start

### Windows

1. Install [Anaconda](https://www.anaconda.com/download) or Miniconda.
2. Clone this repository.
3. Double-click `run.bat`. The first start sets everything up, which downloads several hundred MB.

### Linux and macOS

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m RobOtto          # on macOS: mjpython -m RobOtto
```

Linux also needs PortAudio for the microphone and Tk for the control centre (`sudo apt install libportaudio2 python3-tk`). Spoken replies are Windows only. macOS has not been tried.

Say or type a command. The full list is in [docs/commands.md](docs/commands.md).

## Project layout

```text
robotto/
├── run.bat                 start on Windows
├── scripts/setup.bat       one-time setup
├── requirements.txt
├── robotto/                 the Python package  (python -m RobOtto)
│   ├── app.py              main loop: MuJoCo window and control centre
│   ├── config.py           paths and tuning numbers
│   ├── maths.py            geometry helpers
│   ├── simulation.py       MuJoCo model and robot state
│   ├── behaviour/          what each command does: walking, flying, hands
│   ├── motion/             leg kinematics, walking, flight, octopus arms
│   ├── physics/            forces on the hands and the banana
│   ├── perception/         camera, segmentation, LiDAR
│   ├── world/              objects in the room, map and path finding
│   ├── voice/              speech recognition, command parser, replies
│   └── ui/                 control centre window
├── assets/                 scene.xml, arm description, meshes
├── cad/                    Autodesk Fusion model
├── tests/                  parser and behaviour tests
└── docs/                   commands and images
```

## Tests

```bash
pip install pytest
pytest
```

The tests run without a window: they check the command parser, a full pick, fly, land and put-down sequence, and that a weak grip drops the banana.

## What is simulated, and what is not

**Real forces (the hands and the banana).** A second MuJoCo model runs forward in time:

- The banana has mass (0.15 kg) and friction, and gravity acts on it.
- Each finger joint is driven by a motor with limited torque.
- A touch sensor on each fingertip tells the robot whether it holds the banana.
- A weak or bad grip drops it. Say "grip weakly" while the robot holds it, and watch.

**Animated only (everything else).**

- Walking and flying are computed poses, with no balance or thrust.
- The other objects are attached to the hand; they have no weight and cannot slip.
- The banana collides with the room and the fingers, but not with the arms or the body.
- Segmentation labels come from the simulator, not from a neural network.

## Roadmap

1. Give the other objects the same physics as the banana.
2. A proper two-hand grip on the edges of the book, so that fingers do not pass into it; check the bowl, laptop and other objects too.
3. Collisions between the banana and the robot's arms and body.
4. Physics for walking and flying, with balance control.
5. Real SLAM: the robot estimates its own position and recognises objects from its sensors, instead of getting them from the simulator.
6. Learn the grip with deep reinforcement learning.
