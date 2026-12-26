# SLAM and object recognition

The robot builds its own map and works out where it is on it, from its sensors alone. The SLAM code runs in a process
of its own and cannot reach the simulator: a test checks that. Only `slam/sensors.py` reads the true state, to turn it
into sensor readings with faults, and `slam/feed.py`, to measure the error that the Map tab shows.

## The simulated sensors

| Sensor | Faults added |
|---|---|
| 3D LiDAR, 60 000 rays per second | 2 cm range noise, 3 % lost returns, a few false ones, nothing closer than 30 cm |
| Gyroscope | constant drift up to 0.5 °/s, plus noise |
| Accelerometer | constant error up to 0.05 m/s², plus noise |
| Gravity direction (roll and pitch) | 0.25° noise |
| Leg odometry | stride length a few percent wrong, plus random slip; nothing in the air |
| Depth camera | noise growing with the square of the distance, missing pixels |

## How it works

1. **Motion guess** – gyroscope and legs on the floor, gyroscope and accelerometer in the air. The gyroscope's drift
   is learned while standing still.
2. **De-skewing** – each LiDAR sweep (0.15 s) is corrected for the movement made while it was collected.
3. **Scan matching** – the sweep is fitted to a voxel map of nearby keyframes: point-to-plane on surfaces,
   point-to-point on thin things such as chair legs, with the motion guess deciding what the walls cannot.
4. **Keyframes and loop closure** – a keyframe every 30 cm. When the robot is back somewhere, the two visits are
   matched and a pose graph spreads the correction over the whole path.
5. **Lost and found** – if sweeps stop fitting, the robot says so, searches every position and heading on its floor
   plan, checks the best ones in 3D and only believes one after further sweeps fit it too.
6. **Maps** – a floor plan (occupancy grid) and a list of objects. A neural network labels the camera picture, the
   depth camera gives the distance, and each object is kept after several sightings and dropped if it is no longer
   where it was seen.

## The object recognition network

A small encoder-decoder network (29 classes, 97 % of pixels right on unseen pictures, mean IoU 0.82), trained on 9000 rendered pictures of this room with the furniture,
objects, lighting and colours shuffled. It runs with ONNX Runtime on the processor. **It knows this simulated room and
nothing else:** it would not recognise real objects in camera pictures.

To train it again:

```bash
pip install -r requirements-train.txt
MUJOCO_GL=egl python tools/make_dataset.py 9000 data/train.npz
MUJOCO_GL=egl SEED=2 python tools/make_dataset.py 600 data/check.npz
python tools/train_detector.py data/train.npz data/check.npz
```

## Measuring it

```bash
python tools/evaluate_slam.py               # walking, flying, being moved
python tools/evaluate_slam.py --objects     # objects on the map against the truth (needs rendering)
```

## Limits

- The room is static apart from what the robot itself moves. People walking about have not been tried.
- The sensors' positions on the robot are known exactly, and so is the height of its body when it stands.
- Put somewhere it has never seen, it stays lost until it gets back to a part it knows.
- Walking to things and picking them up use this map. To pick something up, the camera measures it again up close and
  fits its known shape to the points (`perception/fit.py`), so the robot knows the shapes of things beforehand, not where
  they are. Putting something down still asks the simulator about the surface.
