# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from vertigo_rl.tasks.wall_climb_direct.config.vertigo.agents.rsl_rl_ppo_cfg import PPORunnerCfg as WallClimbPPORunnerCfg


@configclass
class PPORunnerCfg(WallClimbPPORunnerCfg):
    """Same PPO settings as the wall-climb task; separate log folder."""

    max_iterations = 1000
    experiment_name = "vertigo_drive_to_point"

    def __post_init__(self):
        # less random thrust at the start: with 50 N of thrust, wide exploration just launches the robot away
        self.actor.distribution_cfg.init_std = 0.5
