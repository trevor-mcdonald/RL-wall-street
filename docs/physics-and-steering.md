# Realistic Physics and Front-Wheel Steering

This page covers two updates to the simulation:

1. **Realistic physics.** The robot in Isaac Lab now uses the real robot's measured masses, inertia, thrust and
   servo specs, with part positions taken from our CAD.
2. **Front-wheel steering and a drive-to-point task.** The robot can now steer its front wheels, and a new training
   task teaches it to drive to a chosen point on the floor and stop there.

---

## 1. Realistic physics

Until this update the simulated robot was a placeholder: a 2 kg box with made-up thrust. We replaced each value with
a measurement, a datasheet value or the CAD, and marked the few values that are still estimates.

### Measured values

| Property | Before (placeholder) | Now | Source |
|---|---|---|---|
| Total mass | 2.00 kg | **2.63 kg** | Weighed |
| Prop unit (motor 121 g + prop 26 g) | 0.105 kg | **0.147 kg** each | Weighed |
| Wheel + mount | 0.06 kg | **0.112 kg** each | Weighed |
| Battery (6S LiPo, at the center of mass) | — | **0.629 kg** (part of the chassis) | Weighed |
| Pitch inertia (the axis the robot flips about onto the wall) | ~0.04 kg·m² | **0.0657 kg·m²** | Measured |
| Max thrust per prop | 15.7 N | **25.2 N** | Thrust stand, at the 40 A current limit |
| Tilt servo | 5 N·m, 8 rad/s, continuous rotation | **2.47 N·m, 6.28 rad/s, 300° range** | goBILDA 2000-0025-0002 datasheet (7.4 V) |
| Wheel diameter | 0.12 m | **0.20 m** (7.9 in) | Measured |
| Propeller | 0.18 m | **0.267 m** (10.5 × 5 in) | Part spec |
| Chassis length × width | 0.36 × 0.30 m | **0.568 × 0.362 m** | Measured |
| Friction (tyres on drywall and carpet) | 1.0 | **0.4** (conservative) | Estimate for rubber bands |

### Geometry from CAD

We read the positions of all 52 parts in the Onshape assembly from its STEP export, so the simulated layout
matches the real robot:

- **Wheels:** ±240 mm front/back and ±216 mm side to side from the center. They hang **55 mm below the chassis**,
  so the chassis rides about 155 mm off the ground.
- **Prop tilt axes:** ±183 mm front/back, 46 mm above the chassis. Each motor sits on its tilt axis, so thrust
  doesn't twist the servo.
- **Chassis frame:** about 30 mm thick (carbon-fiber center frame and aluminum extrusions).

### Matching the measured inertia

How hard it is to flip onto the wall depends mostly on the robot's resistance to rotating about its pitch axis.
We trusted the experimental value (0.0657 kg·m²) over a hand calculation, so the model is built to hit it exactly:

1. The wheels and prop units are placed at their CAD positions with their measured masses. Together they make up
   0.038 kg·m² of the total.
2. The chassis is given whatever inertia remains: 0.028 kg·m². That's about half of what a uniform plate of the
   same size and mass would have, which fits a 629 g battery concentrated at the center.
3. A separate bottom-up estimate from the CAD parts (servos, gimbal rings, corner nodes, extrusions, center frame)
   gives **0.056–0.066 kg·m²**, which agrees with the measurement.

The simulator reports **0.0657 kg·m²** for the assembled robot.

### Thrust

From our thrust-stand test (`thrust_vs_pwm_dec01_ramp_up.csv`):

- Thrust starts at about 1090 µs and reaches **2.57 kgf (25.2 N) per prop at 1600 µs**, which is where the motor
  reaches our 40 A current limit.
- Two props give 50 N against 25.8 N of weight. That's a thrust-to-weight ratio of about 2, enough to climb with
  margin.
- Thrust rises along a curve rather than a straight line with PWM. The policy asks for thrust in newtons, and on
  the real robot a lookup table from this test converts that to PWM.

### Servo range

The tilt servos have 300° of travel, not continuous rotation. The servo's center position holds the prop disc
**parallel to the chassis, blowing air away from it**, so the thrust pushes the robot into whatever surface it's on.
From there the servo turns ±150°:

- Every direction that pushes into the wall, from straight up the wall to straight down it (180°), is reachable,
  with 60° to spare at each end.
- The spare range lets the props push forward-and-up while the robot is still on the floor, which helps the flip.
- The only unreachable directions are a 60° wedge around "pull straight off the surface," which we never want.

On the real robot this needs the servo driven with the wide pulse range (about 500–2500 µs). A standard 1000–2000 µs
signal gives much less travel.

### A friction setting that never took effect

The physics engine (Newton / MuJoCo-Warp) uses the **larger** friction of the two surfaces in contact. The robot's
parts defaulted to 1.0, so the floor and wall friction settings never had any effect, and **every training run
before this update used friction 1.0**. That made climbing easier than it should be. The robot now has its own
material, and we checked that every contact uses 0.4.

### Still estimated

- **Motor spin-up time:** 0.08 s, estimated for 10-inch props. A slow-motion video of a throttle step would pin it
  down.
- **Prop yaw torque:** 0.017 N·m per N of thrust, a typical value for this prop size.
- **Friction:** 0.4, deliberately low. A tilting-board test would measure it.
- **Simplified shapes:** the chassis is a box, the wheels are spheres and the props are discs. The props don't
  collide with their own frame.

---

## 2. Front-wheel steering and the drive-to-point task

### Steering model

- The **two front wheels steer together**, ±35°.
- The wheels have **no drive motors**: the props push the robot and the front wheels pick the direction, like a land
  yacht.
- The steering servo is assumed strong enough and the steering hardware is assumed to be in the measured wheel
  mass. Both are placeholders until the steering subsystem is added to the main CAD assembly.
- In the wall-climb task, steering is locked straight.

**Checking the physics:** at walking speed with full lock, the simulated robot turns on a **0.80 m** radius. The
bicycle model (wheelbase / tan 35°, measured at the robot's center) predicts **0.73 m**; the extra 10% is tyre slip
on carpet.

**A real limit to plan around:** at full thrust the robot reaches about 5 m/s. At that speed, tyre grip of 0.4 can
only support a turn of radius v² / (0.4 g) ≈ 4 m, even with the wheels at full lock. Tight maneuvers need low speed,
so controlling the props matters as much as steering.

### The task

The robot starts on the carpet facing a random direction. A target point is placed 0.5–2.5 m away in any
direction, often behind the robot. To succeed, the robot must end the 15-second episode **within 15 cm of the
target and stopped (under 0.1 m/s)**.

- **Policy outputs (5):** a force command for each prop (direction and strength) and a steering angle.
- **Policy inputs:** the IMU (gyro, accelerometer, gravity direction) and the target's position relative to the
  robot, with 3 cm of noise added. This assumes the real robot will have a position source, such as external
  tracking, a camera or wheel odometry. The team hasn't chosen one yet.
- **Rewards:** for getting closer, for being near the target, and for stopping at it. Penalties for wasted thrust,
  jerky commands, bouncing, and tipping over, flying or leaving the area.

### First results

After about 7 minutes of training (1000 iterations, 4096 simulated robots), evaluated on 1024 robots with one full
episode each:

| Measure | Result |
|---|---|
| Success (within 15 cm and stopped at the end) | 26% |
| Ended within 0.3 m / within 0.5 m | 54% / 79% |
| Median final distance | 0.26 m (robot stopped) |
| Got within 0.3 m at some point | 68%, typically within 1.4 s |
| Tipped over, flew or left the area | 6% |

The robot reliably drives to the target and stops near it. The last 15 cm is the hard part, because the robot has
no brakes: it has to swing the props around and push backward to stop.

### Next steps

- Add the steering subsystem to the main CAD and update the steering geometry, servo and mass.
- Choose the real robot's position source and set the noise to match it.
- Train longer and tune the rewards for final precision.
- Combine the tasks: drive to a spot by the wall, then climb.

---

## Reproducing this

```bash
source ~/isaacsim-venv/bin/activate          # Isaac Sim + Isaac Lab environment
cd RL-wall-street

python scripts/smoke_test.py                 # wall physics checks (5)
python scripts/smoke_test_drive.py           # steering physics checks (4)

# train (no window, fast)
isaaclab train --rl_library rsl_rl --task VertigoRl-Drive-To-Point-Vertigo-Direct --num_envs 4096
isaaclab train --rl_library rsl_rl --task VertigoRl-Wall-Climb-Vertigo-Direct --num_envs 4096

# watch a trained policy in Isaac Sim
isaaclab play --rl_library rsl_rl --task VertigoRl-Drive-To-Point-Vertigo-Direct \
    --num_envs 16 --viz kit --checkpoint latest --real-time

# score it
python scripts/evaluate_drive.py --policy logs/rsl_rl/vertigo_drive_to_point/<run>/exported/policy.pt
```

To change the robot's physical values, edit the `PARAMETERS` block in `scripts/make_vertigo_urdf.py`, then rebuild
the model:

```bash
python scripts/make_vertigo_urdf.py
python ~/IsaacLab/scripts/tools/convert_urdf.py \
    src/vertigo_rl/assets/data/vertigo/vertigo.urdf src/vertigo_rl/assets/data/vertigo/usd
```

Thrust, servo and friction values live in `src/vertigo_rl/assets/vertigo.py`.
