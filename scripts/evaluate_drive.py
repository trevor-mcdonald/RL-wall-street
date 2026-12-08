"""Evaluate a trained drive-to-point policy: one full episode per robot, then report how close it got and stayed.

Usage (after `isaaclab play` has exported the policy once):
    python scripts/evaluate_drive.py --policy logs/rsl_rl/vertigo_drive_to_point/<run>/exported/policy.pt
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--policy", required=True, help="Path to exported/policy.pt (TorchScript).")
parser.add_argument("--num_envs", type=int, default=1024)
add_launcher_args(parser)
args_cli, overrides = parser.parse_known_args()

import sys  # noqa: E402

sys.argv = sys.argv[:1] + overrides  # Hydra overrides such as env.target_noise_std=0.1

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import vertigo_rl.tasks  # noqa: E402,F401
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

TASK = "VertigoRl-Drive-To-Point-Vertigo-Direct"


@torch.inference_mode()
def main():
    env_cfg, _ = resolve_task_config(TASK, "")
    env_cfg.scene.num_envs = args_cli.num_envs
    args_cli.device = env_cfg.sim.device
    with launch_simulation(env_cfg, args_cli):
        env = gym.make(TASK, cfg=env_cfg)
        u = env.unwrapped
        policy = torch.jit.load(args_cli.policy, map_location=u.device).eval()
        obs, _ = env.reset()
        n = u.num_envs
        start_dist = u._dist.clone()
        done_once = torch.zeros(n, dtype=torch.bool, device=u.device)
        terminated = torch.zeros_like(done_once)
        min_dist = start_dist.clone()
        reach_time = torch.full((n,), float("nan"), device=u.device)
        final_dist = torch.zeros(n, device=u.device)
        final_speed = torch.zeros(n, device=u.device)
        steps = int(u.max_episode_length)
        for k in range(steps):
            # the state before each step; the env resets a robot inside the step that ends its episode, so the last
            # value recorded here is the robot's real final state
            final_dist.copy_(torch.where(done_once, final_dist, u._dist))
            final_speed.copy_(torch.where(done_once, final_speed, u._speed()))
            obs, _, term, trunc, _ = env.step(policy(obs["policy"]))
            alive = ~done_once
            d = torch.where(term | trunc, final_dist, u._dist)  # robots reset in this step: use their last real value
            min_dist = torch.where(alive, torch.minimum(min_dist, d), min_dist)
            first = alive & torch.isnan(reach_time) & (d < 0.3)
            reach_time = torch.where(first, torch.full_like(reach_time, (k + 1) * u.step_dt), reach_time)
            # an episode that terminates early counts as a failure
            terminated |= alive & term
            done_once |= term | trunc

        ok = ~terminated
        success = ok & (final_dist < u.cfg.success_radius) & (final_speed < u.cfg.success_speed)
        q = torch.quantile(final_dist[ok], torch.tensor([0.25, 0.5, 0.75], device=u.device)) if ok.any() else None
        print(f"\n============ drive-to-point evaluation ({n} robots, start distance "
              f"{u.cfg.target_distance[0]}-{u.cfg.target_distance[1]} m) ============")
        print(f"  success (within {u.cfg.success_radius} m and < {u.cfg.success_speed} m/s at the end): "
              f"{success.float().mean():.1%}")
        print(f"  ended within 0.3 m: {(ok & (final_dist < 0.3)).float().mean():.1%}   "
              f"within 0.5 m: {(ok & (final_dist < 0.5)).float().mean():.1%}")
        if q is not None:
            print(f"  final distance: median {q[1]:.2f} m (quartiles {q[0]:.2f} - {q[2]:.2f} m), "
                  f"final speed median {final_speed[ok].median():.2f} m/s")
        print(f"  ever got within 0.3 m: {(~torch.isnan(reach_time)).float().mean():.1%}, "
              f"median time to get there {torch.nanmedian(reach_time):.1f} s")
        print(f"  closest approach: median {min_dist.median():.2f} m")
        print(f"  terminated early (tipped / flew / left the arena): {terminated.float().mean():.1%}")
        env.close()


if __name__ == "__main__":
    main()
