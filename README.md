# RobOtto

> Built on 25 and 26 December 2026. The Git history was reorganised by feature afterwards.

A walking and flying robot with two octopus-style arms. It is designed in Autodesk Fusion and driven by voice in a MuJoCo living room.

<p>
<img src="docs/images/logos/fusion.svg" alt="Autodesk Fusion" height="34">
<img src="docs/images/logos/python.svg" alt="Python" height="34">
<img src="docs/images/logos/mujoco.svg" alt="MuJoCo" height="34">
<img src="docs/images/logos/numpy.svg" alt="NumPy" height="34">
<img src="docs/images/logos/whisper.svg" alt="Whisper" height="34">
<img src="docs/images/logos/anaconda.svg" alt="Anaconda" height="34">
<img src="docs/images/logos/windows.svg" alt="Windows" height="34">
<img src="docs/images/logos/powershell.svg" alt="PowerShell" height="34">
<img src="docs/images/logos/pytest.svg" alt="pytest" height="34">
<img src="docs/images/logos/github.svg" alt="GitHub" height="34">
</p>

<p><img src="docs/images/sim_live_window.png" alt="The running program with camera, depth, segmentation and LiDAR panels"></p>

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

Hardware represented in the model:

<p>
<img src="docs/images/logos/intel.svg" alt="Intel RealSense D435i" height="34">
<img src="docs/images/logos/nvidia.svg" alt="NVIDIA Jetson Xavier" height="34">
<img src="docs/images/logos/amd.svg" alt="AMD Kria KV260" height="34">
</p>

The head also carries the neck joint, microphone and speaker openings, and the 3D LiDAR sits under it.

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

Linux also needs PortAudio for the microphone (`sudo apt install libportaudio2`). Spoken replies are Windows only. macOS has not been tried.

Say or type a command. The full list is in [docs/commands.md](docs/commands.md).

## Project layout

```text
robotto/
├── run.bat                 start on Windows
├── scripts/setup.bat       one-time setup
├── requirements.txt
├── robotto/                 the Python package  (python -m RobOtto)
│   ├── app.py              viewer window and main loop
│   ├── config.py           paths and tuning numbers
│   ├── maths.py            geometry helpers
│   ├── simulation.py       MuJoCo model and robot state
│   ├── behaviour/          what each command does: walking, flying, hands
│   ├── motion/             leg kinematics, walking, flight, octopus arms
│   ├── perception/         camera, segmentation, LiDAR
│   ├── world/              objects in the room, map and path finding
│   ├── voice/              speech recognition, command parser, replies
│   └── ui/                 on-screen panels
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

The tests run without a window: they check the command parser and a full pick, fly, land and put-down sequence.

## What is simulated, and what is not

The motion is **kinematic**: poses are computed and shown, with no forces.

- Objects have no weight or friction in use, and a grip cannot fail.
- The fingers have no motors or touch sensors.
- Walking and flight are animated, not balanced or controlled.
- Segmentation labels come from the simulator, not from a neural network.

## Roadmap

1. Mass and friction for the banana, so gravity acts on it.
2. Finger joints driven by motors with limited strength.
3. Touch sensors on the fingertips, so the robot can tell whether it holds something.
4. Simulation running forward in time, so a weak grip drops the object.

Longer term: learning these skills with deep reinforcement learning.
