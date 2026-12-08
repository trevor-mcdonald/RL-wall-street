# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Drive-to-point task for the Vertigo robot: reach a target point on the (carpet) floor and stop there.

The robot has no drive motors: the two tilting propellers push it and the front wheels steer (+/-35 deg, together).
Every 20 ms the policy outputs

    [front_fx, front_fz, rear_fx, rear_fz, steer]   (each in [-1, 1])

The first four are the same propeller commands as the wall-climb task (see vertigo_rl/propulsion.py); ``steer`` is
the front-wheel angle as a fraction of steer_limit (+ = turn left).

The policy sees the IMU and the target's position relative to the robot (in the robot's heading frame). That
assumes some position source on the real robot (external tracking / camera / odometry). TO BE DECIDED by the team;
``target_noise_std`` sets how good it is.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from vertigo_rl.assets import (
    PROP_TORQUE_COEFF,
    RIDE_HEIGHT,
    STEER_JOINTS,
    STEER_LIMIT,
    THRUST_MAX,
    THRUST_TIME_CONSTANT,
    TILT_LIMIT,
    VERTIGO_CFG,
    WHEEL_RADIUS,
)
from vertigo_rl.tasks.wall_climb_direct.config.vertigo.env_cfg import FLOOR_MATERIAL, WallClimbPhysicsCfg


@configclass
class DriveToPointSceneCfg(InteractiveSceneCfg):
    """Carpet floor + the robot (no wall)."""

    robot: ArticulationCfg = VERTIGO_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    ground: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.CuboidCfg(
            size=(800.0, 800.0, 0.1),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            physics_material=FLOOR_MATERIAL,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.32, 0.35)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.05)),
    )
    light: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
    )


@configclass
class DriveToPointEnvCfg(DirectRLEnvCfg):
    """Configuration for the Vertigo drive-to-point environment."""

    # env: physics at 200 Hz, policy at 50 Hz
    decimation = 4
    episode_length_s = 15.0
    history_length = 4  # actor sees the last N sensor frames
    action_space = 5
    observation_space = 84  # actor size; recomputed by the env
    state_space = 30  # critic size; recomputed by the env

    sim: SimulationCfg = SimulationCfg(dt=1 / 200, render_interval=decimation, physics=WallClimbPhysicsCfg())
    # robots drive up to ~3 m from their start: keep neighbouring environments well apart
    scene: DriveToPointSceneCfg = DriveToPointSceneCfg(num_envs=4096, env_spacing=8.0, replicate_physics=True)

    # ---- robot interface (names must match the URDF) ----
    tilt_joint_names = ["front_tilt", "rear_tilt"]
    steer_joint_names = STEER_JOINTS
    wheel_body_names = ["wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr"]
    prop_body_names = ["front_prop", "rear_prop"]
    wheel_radius = WHEEL_RADIUS  # [m]
    ride_height = RIDE_HEIGHT  # [m] body origin to the floor when resting on the wheels
    tilt_limit = TILT_LIMIT  # [rad]
    steer_limit = STEER_LIMIT  # [rad]

    # ---- propulsion (values and sources in vertigo_rl/assets/vertigo.py) ----
    thrust_max = THRUST_MAX
    thrust_time_constant = THRUST_TIME_CONSTANT
    prop_torque_coeff = PROP_TORQUE_COEFF
    min_thrust_for_tilt = 0.05

    # ---- sensors ----
    gyro_noise_std = 0.02  # [rad/s]  ICM-45686 + vibration
    gravity_noise_std = 0.02  # [-]
    accel_noise_std = 0.05  # [g]
    target_noise_std = 0.03  # [m] error of the robot-to-target position estimate. PLACEHOLDER (depends on the source)

    # ---- task ----
    target_distance = (0.5, 2.5)  # [m] from the start position, in any direction
    start_yaw_range = 3.14159  # [rad] start heading uniformly in +/- this (target can be behind the robot)
    success_radius = 0.15  # [m] "at the target"
    success_speed = 0.1  # [m/s] "stopped"
    arena_radius = 3.5  # [m] terminate beyond this distance from the start
    contact_tolerance = 0.015  # [m] wheel counts as touching the floor within this gap
    airborne_time_limit = 0.3  # [s] terminate if no wheel touches the floor for this long
    max_tilt_cos = 0.5  # terminate if the body tilts more than 60 deg (gravity z in body frame > -this)

    # ---- rewards ----
    rew_progress = 5.0  # per metre closed toward the target
    rew_approach = 1.0  # exp(-d^2 / (2 * approach_radius^2)), per second: a wider pull toward the target
    approach_radius = 0.5  # [m]
    rew_near_target = 2.0  # exp(-d^2 / (2 * success_radius^2)), per second
    rew_stopped_at_target = 3.0  # near_target * exp(-|v|^2 / 0.02), per second
    rew_thrust = -0.1  # mean squared normalised thrust, per second
    rew_action_rate = -0.05  # squared action change, per second
    rew_tilt_rate = -0.05  # squared roll/pitch rate (don't bounce or tip), per second
    rew_terminated = -3.0  # once, when the robot tips / flies / leaves the arena

    def __post_init__(self) -> None:
        """Set the viewer camera."""
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(-3.5, -3.5, 3.0), lookat=(0.0, 0.0, 0.0))
