# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Articulation configuration for the Vertigo-style wall-climbing robot.

The USD is generated from ``scripts/make_vertigo_urdf.py`` -> ``vertigo.urdf`` -> ``usd/vertigo/vertigo.usda``.
Re-run both scripts after changing the robot geometry.
"""

from pathlib import Path

from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

VERTIGO_USD_PATH = Path(__file__).resolve().parent / "data" / "vertigo" / "usd" / "vertigo" / "vertigo.usda"

TILT_JOINTS = ["front_tilt", "rear_tilt"]
WHEEL_JOINTS = ["wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr"]
PROP_BODIES = ["front_prop", "rear_prop"]
STEER_JOINTS = ["steer_fl", "steer_fr"]  # front wheels, steered together

# must match scripts/make_vertigo_urdf.py
WHEEL_RADIUS = 0.1003  # [m] 7.9 in diameter
WHEEL_DROP = 0.055  # [m] wheel centres sit this far below the chassis centre (body origin)
RIDE_HEIGHT = WHEEL_RADIUS + WHEEL_DROP  # [m] body origin to the surface when resting on the wheels
TILT_LIMIT = 2.618  # [rad] +/-150 deg (300 deg servo range)
STEER_LIMIT = 0.6109  # [rad] +/-35 deg front-wheel steering (PLACEHOLDER until the steering CAD is integrated)
SERVO_TORQUE = 2.47  # [N m] goBILDA 25-2 stall torque at 7.4 V
SERVO_SPEED = 6.28  # [rad/s] goBILDA 25-2 no-load speed at 7.4 V (60 RPM)

# propulsion: 10.5x5 props on 6S LiPo (shared by every task)
THRUST_MAX = 25.2  # [N] per prop: measured 2.57 kgf at 1600 us = the 40 A current limit (thrust_vs_pwm_dec01_ramp_up.csv)
THRUST_TIME_CONSTANT = 0.08  # [s] first-order spin-up lag. ESTIMATE for ~10 in props (not measured)
PROP_TORQUE_COEFF = 0.017  # [m] reaction (yaw) torque per Newton of thrust, typical 10x5 prop; props counter-rotate

# Rubber-band tyres. Newton/MuJoCo uses the LARGER friction of the two touching bodies, so the robot's own value
# must not exceed the surfaces' (env_cfg.py), or it would override them. 0.4 = deliberately conservative.
ROBOT_MATERIAL = sim_utils.RigidBodyMaterialCfg(static_friction=0.4, dynamic_friction=0.4, restitution=0.0)

VERTIGO_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(VERTIGO_USD_PATH),
        physics_material=ROBOT_MATERIAL,
        rigid_props=[
            sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True),
            PhysxRigidBodyCfg(
                max_linear_velocity=100.0,
                max_angular_velocity=100.0,
                max_depenetration_velocity=10.0,
                enable_gyroscopic_forces=True,
            ),
        ],
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=1,
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, RIDE_HEIGHT + 0.002), joint_pos={".*": 0.0}),
    actuators={
        # position-controlled tilt servos, 300 deg range (one per propeller, axis = body Y)
        "tilt_servos": ImplicitActuatorCfg(
            joint_names_expr=TILT_JOINTS,
            joint_effort_limit=SERVO_TORQUE,
            joint_velocity_limit=SERVO_SPEED,
            stiffness=20.0,
            damping=1.0,
        ),
        # front-wheel steering: position-controlled, servo assumed strong enough (not chosen yet)
        "steering": ImplicitActuatorCfg(
            joint_names_expr=STEER_JOINTS,
            joint_effort_limit=10.0,
            joint_velocity_limit=6.0,
            stiffness=20.0,
            damping=1.0,
        ),
        # free-rolling wheels: no motor, just a little bearing friction
        "wheels": ImplicitActuatorCfg(
            joint_names_expr=WHEEL_JOINTS,
            joint_effort_limit=0.01,
            stiffness=0.0,
            damping=0.002,
        ),
    },
)
"""Vertigo-style robot: 4 free-rolling wheels (front pair steers +/-35 deg) + 2 propellers on +/-150 deg tilt joints."""
