"""Physics sanity checks for front-wheel steering (drive-to-point task), with scripted commands.

The props push the robot forward (it has no drive motors) and the front wheels steer.

  1. steering straight, props push forward  -> drives straight
  2. steering full left (+35 deg)           -> turns left on a circle close to the bicycle-model radius
  3. steering full right (-35 deg)          -> turns right
  4. steering command past the limit        -> wheels stop at +/-35 deg

Bicycle model: rear axle turning radius = wheelbase / tan(steer); at the robot's centre (half a wheelbase ahead of
the rear axle) R = sqrt(R_rear^2 + (wheelbase/2)^2). That only holds at low speed: tyre grip (friction 0.4) caps the
sideways acceleration at ~0.4 g, so at speed v the tightest circle is ~v^2 / (0.4 g) (about 4 m at 4 m/s). The checks
therefore drive slowly (~1 m/s), pushing mostly down into the floor (more grip) and a little forward.

Usage:
    python scripts/smoke_test_drive.py
"""

import argparse
import math

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--num_envs", type=int, default=16)
add_launcher_args(parser)
args_cli = parser.parse_args()

import sys  # noqa: E402

sys.argv = sys.argv[:1]

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import vertigo_rl.tasks  # noqa: E402,F401
from isaaclab.utils.math import euler_xyz_from_quat, wrap_to_pi  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

TASK = "VertigoRl-Drive-To-Point-Vertigo-Direct"
WHEELBASE = 0.48  # [m] front-to-rear axle (scripts/make_vertigo_urdf.py: 2 * WHEEL_X)
PUSH = 0.08  # fraction of thrust_max per prop for driving (slow, ~1 m/s after 2.5 s)


def main():
    env_cfg, _ = resolve_task_config(TASK, "")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.episode_length_s = 60.0
    env_cfg.arena_radius = 1e3
    env_cfg.start_yaw_range = 0.0  # everyone starts facing +x
    args_cli.device = env_cfg.sim.device

    with launch_simulation(env_cfg, args_cli):
        env = gym.make(TASK, cfg=env_cfg)
        u = env.unwrapped
        steer_lim = math.degrees(u.cfg.steer_limit)
        results = {}

        def yaw():
            return euler_xyz_from_quat(u.robot.data.root_quat_w.torch)[2]

        @torch.inference_mode()
        def drive(steer: float, seconds: float):
            """Props push mostly down, a little forward; returns heading change, path length, net displacement, steer."""
            env.reset()
            # force on the robot (fx, fz) per prop: mostly into the floor (grip), a little forward
            fx, fz = 0.3, -1.0
            k = PUSH / math.hypot(fx, fz)
            act = torch.tensor([fx * k, fz * k, fx * k, fz * k, steer], device=u.device).expand(u.num_envs, -1)
            prev_yaw, turned = yaw(), torch.zeros(u.num_envs, device=u.device)
            prev_pos = u.robot.data.root_pos_w.torch[:, :2].clone()
            start, path = prev_pos.clone(), torch.zeros(u.num_envs, device=u.device)
            for _ in range(int(seconds / u.step_dt)):
                env.step(act)
                y = yaw()
                turned += wrap_to_pi(y - prev_yaw)
                prev_yaw = y
                p = u.robot.data.root_pos_w.torch[:, :2]
                path += torch.linalg.norm(p - prev_pos, dim=-1)
                prev_pos = p.clone()
            steer_deg = math.degrees(u.robot.data.joint_pos.torch[:, u._steer_ids].mean().item())
            disp = torch.linalg.norm(prev_pos - start, dim=-1)
            return turned.mean().item(), path.mean().item(), disp.mean().item(), steer_deg

        # 1) straight
        turned, path, disp, _ = drive(0.0, 2.5)
        results["straight steering drives straight"] = (
            path > 0.5 and abs(math.degrees(turned)) < 10,
            f"path {path:.2f} m, heading change {math.degrees(turned):+.1f} deg",
        )

        # 2) / 3) full left / right: radius from path length / heading change
        r_rear = WHEELBASE / math.tan(u.cfg.steer_limit)
        r_model = math.hypot(r_rear, WHEELBASE / 2)
        for name, steer, sign in (("left", 1.0, 1), ("right", -1.0, -1)):
            turned, path, disp, steer_deg = drive(steer, 2.5)
            radius = path / max(abs(turned), 1e-6)
            results[f"full {name} turns {name}"] = (
                sign * turned > math.radians(15) and 0.8 * r_model < radius < 1.3 * r_model,
                f"turned {math.degrees(turned):+.0f} deg over {path:.2f} m: radius {radius:.2f} m "
                f"(bicycle model {r_model:.2f} m), steer {steer_deg:+.0f} deg",
            )

        # 4) limits: the policy's action is already capped at +/-1 = +/-steer_limit; check the joint really gets there
        _, _, _, s_left = drive(1.0, 0.5)
        _, _, _, s_right = drive(-1.0, 0.5)
        results["steering reaches its limits"] = (
            abs(s_left - steer_lim) < 3 and abs(s_right + steer_lim) < 3,
            f"{s_left:+.1f} / {s_right:+.1f} deg (want +/-{steer_lim:.0f})",
        )

        print("\n============ drive smoke test ============")
        ok = True
        for name, (passed, detail) in results.items():
            ok &= passed
            print(f"  [{'PASS' if passed else 'FAIL'}] {name:36s} {detail}")
        print("==========================================")
        env.close()
        raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
