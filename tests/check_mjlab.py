#!/usr/bin/env python3
"""mjlab 屈伸・前傾タスクのスモークテスト．

登録済みタスクを少数の並列環境で生成し，ゼロ行動で数ステップ進めて観測・行動の次元と
NaN の有無を確認する．既定は最新段階の Lean-V5（policy 67 次元，行動 13 次元）．

使い方（リポジトリのルートで）:
  pixi run -e mjlab python -m tests.check_mjlab
  pixi run -e mjlab python -m tests.check_mjlab --task Unitree-G1-23Dof-Squat --num_envs 8
  pixi run -e mjlab python -m tests.check_mjlab --all   # 全 Squat 系タスクの設定生成のみ確認
"""

from __future__ import annotations

import argparse
import os

DEFAULT_TASK = "Unitree-G1-23Dof-Squat-Upright-Deep-Robust-Lean-V5"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default=DEFAULT_TASK, help="検証するタスク ID")
    parser.add_argument("--num_envs", type=int, default=4, help="並列環境数")
    parser.add_argument("--steps", type=int, default=20, help="ゼロ行動で進めるステップ数")
    parser.add_argument("--device", default="cuda:0", help="実行デバイス")
    parser.add_argument("--all", action="store_true", help="登録済み Squat 系タスク全ての設定生成のみ確認")
    args = parser.parse_args()

    os.environ.setdefault("MUJOCO_GL", "egl")

    import torch
    import mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg

    import gym_modules.mjlab.tasks  # noqa: F401  （Squat 系タスクの登録）

    squat_tasks = [t for t in list_tasks() if t.startswith("Unitree-G1-23Dof-Squat")]
    print(f"[INFO] 登録済み Squat 系タスク: {len(squat_tasks)} 件")
    for t in squat_tasks:
        print(f"  - {t}")

    if args.all:
        for t in squat_tasks:
            load_env_cfg(t)
            load_env_cfg(t, play=True)
            load_rl_cfg(t)
        print(f"[OK] {len(squat_tasks)} タスクの設定生成に成功")
        return

    if args.task not in squat_tasks:
        raise SystemExit(f"[ERROR] 未登録のタスク: {args.task}")

    env_cfg = load_env_cfg(args.task)
    agent_cfg = load_rl_cfg(args.task)
    env_cfg.scene.num_envs = args.num_envs

    env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    obs = env.get_observations()
    dims = {k: tuple(v.shape) for k, v in obs.items()}
    print(f"[INFO] 観測: {dims}")
    print(f"[INFO] 行動次元: {env.num_actions}")

    actions = torch.zeros(args.num_envs, env.num_actions, device=env.device)
    for _ in range(args.steps):
        obs, rew, dones, _extras = env.step(actions)
    bad = [k for k, v in obs.items() if not torch.isfinite(v).all()]
    if bad or not torch.isfinite(rew).all():
        raise SystemExit(f"[ERROR] 非有限値を検出: obs={bad}, reward finite={bool(torch.isfinite(rew).all())}")

    robot = env.unwrapped.scene["robot"]
    pelvis_z = robot.data.root_link_pos_w[:, 2]
    print(f"[INFO] {args.steps} ステップ後の骨盤高さ [m]: {pelvis_z.cpu().numpy().round(3)}")
    print(f"[INFO] 報酬: {rew.cpu().numpy().round(4)}, 終了: {dones.cpu().numpy()}")
    print("[OK] スモークテスト完了")
    env.close()


if __name__ == "__main__":
    main()
