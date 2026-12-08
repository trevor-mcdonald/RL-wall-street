"""Propeller model shared by every Vertigo task: tilt servos + one-way thrust with a first-order spin-up lag.

Each propeller is commanded with the force it should put on the robot, as a 2D vector in the body x-z plane
(fx, fz), each component in [-1, 1]. The vector's direction becomes the tilt-servo target (clamped to the servo
range), its length (capped at 1) times ``thrust_max`` becomes the thrust command. Thrust acts along the prop link's
local -Z (the props blow air along +Z, away from the robot) with a reaction yaw torque; the props counter-rotate.
"""

from __future__ import annotations

import torch


class PropellerModel:
    """Turns per-prop force commands into servo targets and lagged thrust, and applies the thrust to the robot."""

    def __init__(self, robot, cfg, num_envs: int, physics_dt: float, device):
        """``cfg`` needs: tilt_joint_names, prop_body_names, tilt_limit, thrust_max, thrust_time_constant,
        prop_torque_coeff, min_thrust_for_tilt."""
        self.robot = robot
        self.cfg = cfg
        tilt_ids, _ = robot.find_joints(cfg.tilt_joint_names, preserve_order=True)
        prop_ids, _ = robot.find_bodies(cfg.prop_body_names, preserve_order=True)
        self.tilt_ids = torch.tensor(tilt_ids, device=device)
        self.prop_ids = torch.tensor(prop_ids, device=device)
        self.tilt_target = torch.zeros(num_envs, 2, device=device)
        self.thrust_cmd = torch.zeros(num_envs, 2, device=device)
        self.thrust = torch.zeros(num_envs, 2, device=device)  # actual (lagged) thrust [N]
        self._forces = torch.zeros(num_envs, 2, 3, device=device)
        self._torques = torch.zeros(num_envs, 2, 3, device=device)
        self._spin_dir = torch.tensor([1.0, -1.0], device=device)  # counter-rotating props
        self._alpha = min(1.0, physics_dt / cfg.thrust_time_constant)

    def set_command(self, prop_actions: torch.Tensor) -> None:
        """prop_actions: (N, 4) = [front_fx, front_fz, rear_fx, rear_fz], already clamped to [-1, 1]."""
        vec = prop_actions.view(-1, 2, 2)
        mag = torch.linalg.norm(vec, dim=-1).clamp(max=1.0)
        # the force on the robot points along -prop_z = -(sin t, cos t) in body (x, z)  =>  t = atan2(-fx, -fz)
        desired = torch.atan2(-vec[..., 0], -vec[..., 1])
        # the servo cannot turn all the way round: directions in the dead zone go to the nearest end of the range
        target = desired.clamp(-self.cfg.tilt_limit, self.cfg.tilt_limit)
        steer = mag > self.cfg.min_thrust_for_tilt  # nearly zero thrust: leave the servo where it is
        self.tilt_target.copy_(torch.where(steer, target, self.tilt_target))
        self.thrust_cmd = mag * self.cfg.thrust_max

    def apply(self) -> None:
        """Call once per physics step: drive the servos, advance the thrust lag and apply the prop wrenches."""
        self.robot.actuators.target_command.set_position_index(value=self.tilt_target, joint_ids=self.tilt_ids)
        self.thrust += self._alpha * (self.thrust_cmd - self.thrust)
        self._forces[..., 2] = -self.thrust
        self._torques[..., 2] = self.cfg.prop_torque_coeff * self.thrust * self._spin_dir
        self.robot.permanent_wrench_composer.set_forces_and_torques_index(
            forces=self._forces, torques=self._torques, body_ids=self.prop_ids, is_global=False
        )
