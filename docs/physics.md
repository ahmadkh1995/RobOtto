# Physics, balance and flight

The robot's body is a physical model: every link has its mass, the joints are driven by motors with
limited torque, the feet touch the floor through contact and friction, and in the air only the thrust
of eight propellers holds it up. Nothing moves the body directly. If the balance fails, it falls.

## How the pieces fit

The commands ("walk to the table", "fly higher") move a **reference**: where the robot should be and
which way it should face. The physical body follows it.

```text
command  ->  reference pose  ->  walker or flight controller  ->  motor torques / thrusts
                                                                        |
                        picture, sensors, hands  <-  where the body really is (MuJoCo, 500 steps a second)
```

| File | What it does |
|---|---|
| `robotto/physics/body.py` | the physical model, built from `assets/scene.xml`; leg kinematics |
| `robotto/physics/balance.py` | standing, stepping, shove recovery |
| `robotto/physics/flyer.py` | flight on rotor thrust |
| `robotto/physics/dynamics.py` | connects them to the commands; take-off and landing |

## Walking

The robot is treated as a weight on a stick (the linear inverted pendulum). What decides whether it
stays up is the **capture point**, where the weight is heading: `centre of mass + velocity x sqrt(height / g)`.

1. **Plan.** Footsteps are chosen a few steps ahead towards the reference pose, and from them the path
   the capture point should follow.
2. **Balance.** The push on the floor is moved within the soles to keep the capture point on that path.
3. **Motors.** Inverse dynamics turns the wanted body acceleration into floor forces and joint torques,
   within each motor's limit (hip 15 to 25 Nm, knee 30 Nm, ankle 12 to 15 Nm).
4. **Shoves.** A landing spot is moved towards where the body is being pushed. A shove while standing
   starts quick steps when the soles alone cannot stop it.

## Flying

The controller tilts the body so that the thrust points where it has to accelerate, and shares force and
turning moments among eight propellers (0 to 44 N each, with a 50 ms lag). Hovering takes a little over
half of the maximum thrust. After touchdown the propellers hand the weight to the legs over 0.6 s.

## Measured in the simulation

Shoves are 0.1 s long, from six directions, at two different moments. 1 Ns moves the 21 kg robot at
about 5 cm/s.

| Shove | 4 Ns | 5 Ns | 6 Ns | 7 Ns | 8 Ns | 9 Ns |
|---|---|---|---|---|---|---|
| Standing: stayed up | 12 of 12 | 12 of 12 | 12 of 12 | 12 of 12 | 10 of 12 | 10 of 12 |
| Walking: stayed up | 12 of 12 | 10 of 12 | 9 of 12 | 9 of 12 | 6 of 12 | 4 of 12 |

Walking, turning and stepping sideways end within 1 or 2 cm of the target. The **Shove** button gives
5 Ns in a random direction.

## Limits

- **Hip yaw joints are needed to turn on two feet**, so each hip has one more motor (also in the
  Fusion model, `cad/robotto.f3d`). The simulator's 3D meshes do not show these motors yet, and the motor
  and bearing in the CAD model are placeholder shapes, not chosen parts.
- **The controllers read the body's true state** from the simulator. A real robot has to estimate it
  from its inertial sensor and joint encoders.
- **The octopus arms and carried things are weights only.** They act on the torso where they are, but
  have no joints, motors or collisions in this model.
- **It cannot get up.** After a fall, "stand up" puts it back on its feet; that is a reset, not a movement.
- **Ideal motors.** No backlash, delay or heating in the joints.
- **Flat floor** only.
