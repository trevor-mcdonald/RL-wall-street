# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Direct-workflow drive-to-point environment for the Vertigo robot (props push, front wheels steer)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import quat_apply_inverse, quat_from_euler_xyz, sample_uniform, yaw_quat

from vertigo_rl.propulsion import PropellerModel

if TYPE_CHECKING:
    from .env_cfg import DriveToPointEnvCfg

GRAVITY = 9.81
ACTOR_FRAME_DIM = 21  # gyro 3 + gravity 3 + accel 3 + target 2 + tilt cmd sin/cos 4 + steer cmd 1 + last action 5
CRITIC_DIM = 30


class DriveToPointEnv(DirectRLEnv):
    """Reach a random point on the floor and stop there.

    Action (5, each in [-1, 1]): [front_fx, front_fz, rear_fx, rear_fz, steer]
        props: see vertigo_rl/propulsion.py; steer: front-wheel angle = steer * steer_limit (+ = left).
    """

    cfg: DriveToPointEnvCfg

    def __init__(self, cfg: DriveToPointEnvCfg, render_mode: str | None = None, **kwargs):
        cfg.observation_space = ACTOR_FRAME_DIM * cfg.history_length
        cfg.state_space = CRITIC_DIM
        super().__init__(cfg, render_mode, **kwargs)

        n, dev = self.num_envs, self.device
        self.robot = self.scene["robot"]
        self.props = PropellerModel(self.robot, self.cfg, n, self.physics_dt, dev)
        steer_ids, _ = self.robot.find_joints(self.cfg.steer_joint_names, preserve_order=True)
        wheel_body_ids, _ = self.robot.find_bodies(self.cfg.wheel_body_names, preserve_order=True)
        self._steer_ids = torch.tensor(steer_ids, device=dev)
        self._wheel_body_ids = torch.tensor(wheel_body_ids, device=dev)

        self.actions = torch.zeros(n, self.cfg.action_space, device=dev)
        self.prev_actions = torch.zeros_like(self.actions)
        self.steer_target = torch.zeros(n, len(steer_ids), device=dev)
        self._obs_history = torch.zeros(n, self.cfg.history_length, ACTOR_FRAME_DIM, device=dev)
        self._history_needs_fill = torch.ones(n, dtype=torch.bool, device=dev)
        self._prev_lin_vel_w = torch.zeros(n, 3, device=dev)

        self.target_w = torch.zeros(n, 3, device=dev)  # world position of the target point (z = 0)
        self.start_w = torch.zeros(n, 3, device=dev)
        self._dist = torch.zeros(n, device=dev)
        self.prev_dist = torch.zeros(n, device=dev)
        self.airborne_time = torch.zeros(n, device=dev)
        self.wheels_on_floor = torch.zeros(n, 4, dtype=torch.bool, device=dev)
        self._why = {k: torch.zeros(n, dtype=torch.bool, device=dev) for k in ("flying", "tipped", "left_arena")}

        self._episode_sums = {
            key: torch.zeros(n, device=dev)
            for key in ("progress", "approach", "near_target", "stopped_at_target", "thrust", "action_rate", "tilt_rate",
                        "terminated")
        }

    # ------------------------------------------------------------------ actions

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.prev_actions.copy_(self.actions)
        self.actions.copy_(actions.clamp(-1.0, 1.0))
        self.props.set_command(self.actions[:, :4])
        self.steer_target.copy_((self.actions[:, 4:5] * self.cfg.steer_limit).expand_as(self.steer_target))

    def _apply_action(self) -> None:
        self.props.apply()
        self.robot.actuators.target_command.set_position_index(value=self.steer_target, joint_ids=self._steer_ids)

    # ---------------------------------------------------------------- sensing

    def _target_in_heading_frame(self) -> torch.Tensor:
        """Target position relative to the robot, rotated into its heading (yaw-only) frame: (N, 2) = (ahead, left)."""
        delta = self.target_w - self.robot.data.root_pos_w.torch
        delta[:, 2] = 0.0
        return quat_apply_inverse(yaw_quat(self.robot.data.root_quat_w.torch), delta)[:, :2]

    def _get_observations(self) -> dict:
        data = self.robot.data
        n, dev = self.num_envs, self.device
        target_h = self._target_in_heading_frame()
        lin_vel_w = data.root_lin_vel_w.torch
        accel_w = (lin_vel_w - self._prev_lin_vel_w) / self.step_dt
        accel_w[:, 2] += GRAVITY
        accel_b = quat_apply_inverse(data.root_quat_w.torch, accel_w) / GRAVITY
        self._prev_lin_vel_w.copy_(lin_vel_w)

        frame = torch.cat(
            (
                data.root_ang_vel_b.torch + self.cfg.gyro_noise_std * torch.randn(n, 3, device=dev),  # 3 gyro
                data.projected_gravity_b.torch + self.cfg.gravity_noise_std * torch.randn(n, 3, device=dev),  # 3
                accel_b + self.cfg.accel_noise_std * torch.randn(n, 3, device=dev),  # 3 accelerometer
                target_h + self.cfg.target_noise_std * torch.randn(n, 2, device=dev),  # 2 where the target is
                torch.sin(self.props.tilt_target),  # 2 where the props were told to point
                torch.cos(self.props.tilt_target),  # 2
                self.steer_target[:, :1] / self.cfg.steer_limit,  # 1 steering command
                self.actions,  # 5
            ),
            dim=-1,
        )
        fill = self._history_needs_fill
        self._obs_history.copy_(torch.where(
            fill.view(-1, 1, 1),
            frame.unsqueeze(1).expand_as(self._obs_history),
            torch.cat((self._obs_history[:, 1:], frame.unsqueeze(1)), dim=1),
        ))
        self._history_needs_fill[:] = False

        tilt = data.joint_pos.torch[:, self.props.tilt_ids]
        critic = torch.cat(
            (
                target_h,  # 2
                self._dist.unsqueeze(-1),  # 1
                data.root_lin_vel_b.torch,  # 3
                data.root_ang_vel_b.torch,  # 3
                data.projected_gravity_b.torch,  # 3
                torch.sin(tilt),  # 2
                torch.cos(tilt),  # 2
                0.1 * data.joint_vel.torch[:, self.props.tilt_ids],  # 2
                self.props.thrust / self.cfg.thrust_max,  # 2
                data.joint_pos.torch[:, self._steer_ids[:1]] / self.cfg.steer_limit,  # 1 actual steering angle
                self.wheels_on_floor.float(),  # 4
                self.actions,  # 5
            ),
            dim=-1,
        )
        return {"policy": self._obs_history.flatten(1), "critic": critic}

    # ------------------------------------------------------------ dones/rewards

    def _speed(self) -> torch.Tensor:
        return torch.linalg.norm(self.robot.data.root_lin_vel_w.torch[:, :2], dim=-1)

    def _success(self) -> torch.Tensor:
        return (self._dist < self.cfg.success_radius) & (self._speed() < self.cfg.success_speed)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        data = self.robot.data
        wheel_z = data.body_pos_w.torch[:, self._wheel_body_ids, 2] - self.scene.env_origins[:, 2:3]
        self.wheels_on_floor.copy_(wheel_z < self.cfg.wheel_radius + self.cfg.contact_tolerance)
        touching = self.wheels_on_floor.any(dim=-1)
        self.airborne_time.copy_(torch.where(touching, torch.zeros_like(self.airborne_time), self.airborne_time + self.step_dt))

        delta = self.target_w - data.root_pos_w.torch
        self._dist.copy_(torch.linalg.norm(delta[:, :2], dim=-1))

        flying = self.airborne_time > self.cfg.airborne_time_limit
        tipped = data.projected_gravity_b.torch[:, 2] > -self.cfg.max_tilt_cos
        away = torch.linalg.norm((data.root_pos_w.torch - self.start_w)[:, :2], dim=-1) > self.cfg.arena_radius
        terminated = flying | tipped | away
        self._why["flying"], self._why["tipped"], self._why["left_arena"] = flying, tipped, away
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return terminated, time_out

    def _get_rewards(self) -> torch.Tensor:
        dt = self.step_dt
        ang_vel = self.robot.data.root_ang_vel_b.torch
        near = torch.exp(-torch.square(self._dist) / (2 * self.cfg.success_radius**2))
        terms = {
            "progress": self.cfg.rew_progress * (self.prev_dist - self._dist),
            "approach": self.cfg.rew_approach
            * torch.exp(-torch.square(self._dist) / (2 * self.cfg.approach_radius**2)) * dt,
            "near_target": self.cfg.rew_near_target * near * dt,
            "stopped_at_target": self.cfg.rew_stopped_at_target * near * torch.exp(-torch.square(self._speed()) / 0.02)
            * dt,
            "thrust": self.cfg.rew_thrust * torch.mean(torch.square(self.props.thrust / self.cfg.thrust_max), dim=-1)
            * dt,
            "action_rate": self.cfg.rew_action_rate * torch.sum(torch.square(self.actions - self.prev_actions), dim=-1)
            * dt,
            "tilt_rate": self.cfg.rew_tilt_rate * torch.sum(torch.square(ang_vel[:, :2]), dim=-1) * dt,
            "terminated": self.cfg.rew_terminated * self.reset_terminated.float(),
        }
        self.prev_dist.copy_(self._dist)
        reward = torch.zeros(self.num_envs, device=self.device)
        for key, value in terms.items():
            reward += value
            self._episode_sums[key] += value
        return reward

    # -------------------------------------------------------------------- reset

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES

        log = self.extras.setdefault("log", {})
        for key, value in self._episode_sums.items():
            log[f"Episode_Reward/{key}"] = value[env_ids].mean() / self.max_episode_length_s
            value[env_ids] = 0.0
        log["Metrics/success_rate"] = (self._success()[env_ids] & self.reset_time_outs[env_ids]).float().mean()
        log["Metrics/final_distance"] = self._dist[env_ids].mean()
        log["Episode_Termination/terminated"] = self.reset_terminated[env_ids].float().mean()
        for key, value in self._why.items():
            log[f"Episode_Termination/{key}"] = value[env_ids].float().mean()

        super()._reset_idx(env_ids)
        n, dev = len(env_ids), self.device
        origins = self.scene.env_origins[env_ids]

        pos = origins.clone()
        pos[:, 2] += self.cfg.ride_height + 0.002
        zeros = torch.zeros(n, device=dev)
        yaw = sample_uniform(-self.cfg.start_yaw_range, self.cfg.start_yaw_range, (n,), dev)
        quat = quat_from_euler_xyz(zeros, zeros, yaw)
        self.robot.write_root_pose_to_sim_index(root_pose=torch.cat((pos, quat), dim=-1), env_ids=env_ids)
        self.robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=dev), env_ids=env_ids)
        joint_pos = self.robot.data.default_joint_pos.torch[env_ids].clone()
        self.robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(joint_pos), env_ids=env_ids)

        # target: random distance and direction from the start
        dist = sample_uniform(*self.cfg.target_distance, (n,), dev)
        ang = sample_uniform(-math.pi, math.pi, (n,), dev)
        target = origins.clone()
        target[:, 0] += dist * torch.cos(ang)
        target[:, 1] += dist * torch.sin(ang)
        self.target_w[env_ids] = target
        self.start_w[env_ids] = pos
        self._dist[env_ids] = dist
        self.prev_dist[env_ids] = dist

        self.airborne_time[env_ids] = 0.0
        self.props.thrust[env_ids] = 0.0
        self.props.tilt_target[env_ids] = 0.0
        self.steer_target[env_ids] = 0.0
        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self._prev_lin_vel_w[env_ids] = 0.0
        self._history_needs_fill[env_ids] = True
