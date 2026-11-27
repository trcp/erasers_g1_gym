#!/usr/bin/env python3
"""Unitree G1（23-DOF / 29-DOF）の強化学習（PPO）トレーニングエントリポイント．"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import yaml
from rsl_rl.runners import OnPolicyRunner

from gym_modules.robot import UnitreeG1

VALID_ROBOT_MODELS = ("g1_23dof", "g1_29dof")
VALID_TASKS = ("walk", "walk_crouch")
LIVE_VIEWER_NUM_ENVS = 1
_CKPT_PATTERN = re.compile(r"^model_(\d+|final)\.pt$")


def resolve_robot_cfg_path(project_root: Path, robot_model: str, robot_cfg: str | None) -> str:
    """ロボットモデル名または明示指定パスからロボット設定 YAML のパス文字列を解決する．"""
    if robot_cfg:
        return robot_cfg
    return str(project_root / "config" / "robot" / f"unitree_{robot_model}.yaml")


def resolve_critic_obs_groups_from_checkpoint(
    checkpoint_path: Path,
    train_cfg: dict[str, Any],
    policy_obs_dim: int,
) -> None:
    """チェックポイント内の Critic 入力次元を確認し，旧形式モデルと後方互換となるよう obs_groups.critic を自動調整する．"""
    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        return

    in_features: int | None = None
    critic_sd = ckpt.get("critic_state_dict")
    if isinstance(critic_sd, dict):
        first_weight = critic_sd.get("mlp.0.weight")
        if first_weight is not None and hasattr(first_weight, "shape") and len(first_weight.shape) >= 2:
            in_features = int(first_weight.shape[1])
        else:
            for norm_key in ("obs_normalizer._mean", "obs_normalizer._std", "obs_normalizer._var"):
                norm_t = critic_sd.get(norm_key)
                if norm_t is not None and hasattr(norm_t, "shape"):
                    in_features = int(norm_t.shape[-1])
                    break
            if in_features is None:
                for key, val in critic_sd.items():
                    if key.endswith(".0.weight") and hasattr(val, "shape") and len(val.shape) >= 2:
                        in_features = int(val.shape[1])
                        break

    if in_features is None:
        model_sd = ckpt.get("model_state_dict")
        if isinstance(model_sd, dict):
            for key in ("critic.0.weight", "critic_mlp.0.weight"):
                val = model_sd.get(key)
                if val is not None and hasattr(val, "shape") and len(val.shape) >= 2:
                    in_features = int(val.shape[1])
                    break

    if in_features == policy_obs_dim:
        obs_groups = train_cfg.setdefault("obs_groups", {})
        obs_groups["critic"] = ["policy"]


def _find_latest_checkpoint(watch_dir: Path) -> tuple[int, Path] | None:
    """指定ログディレクトリ内の最新チェックポイント (iteration, path) を返す．"""
    if not watch_dir.exists():
        return None
    now = time.time()
    candidates: list[tuple[int, Path]] = []
    for path in watch_dir.glob("model_*.pt"):
        match = _CKPT_PATTERN.match(path.name)
        if not match:
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        if stat.st_size == 0 or (now - stat.st_mtime) < 0.25:
            continue
        tag = match.group(1)
        step_id = 10**9 if tag == "final" else int(tag)
        candidates.append((step_id, path))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[-1]


def _run_live_viewer(
    watch_dir: Path,
    train_cfg: dict[str, Any],
    robot_cfg: str | None,
    env_cfg: str | None,
    terrain_cfg: str | None,
    device: str,
    robot_model: str = "g1_23dof",
    show_viewer: bool = True,
    resume_path: Path | None = None,
) -> int:
    """学習タスクが生成する一時チェックポイントを監視し，1 体のみでリアルタイム推論可視化を行う．"""
    robot = UnitreeG1(
        config=robot_cfg,
        env_cfg=env_cfg,
        terrain_cfg=terrain_cfg,
        num_envs=LIVE_VIEWER_NUM_ENVS,
        device=device,
        show_viewer=show_viewer,
        record=False,
    )
    robot.enable_push = False
    robot.enable_debug_vectors = show_viewer
    env = robot.env

    viewer = getattr(robot._scene, "viewer", None)
    if viewer is not None and hasattr(viewer, "set_camera_pose"):
        viewer.set_camera_pose(pos=(2.4, -2.4, 1.4), lookat=(0.0, 0.0, 0.72))

    def _viewer_alive() -> bool:
        if viewer is not None and hasattr(viewer, "is_alive"):
            return bool(viewer.is_alive())
        return True

    def _update_iteration_display(step_val: int) -> None:
        if viewer is None:
            return
        if step_val < 0:
            display_text = "Iteration: 0"
        elif step_val >= 10**8:
            display_text = "Iteration: Final"
        else:
            display_text = f"Iteration: {step_val}"
        py_viewer = getattr(viewer, "_pyrender_viewer", None)
        if py_viewer is not None:
            if hasattr(py_viewer, "set_message_text"):
                py_viewer.set_message_text(display_text)
            if hasattr(py_viewer, "set_caption"):
                py_viewer.set_caption(f"Unitree G1 ({robot_model}) - {display_text}")

    latest = _find_latest_checkpoint(watch_dir)
    init_ckpt = latest[1] if latest is not None else resume_path
    if init_ckpt is not None and init_ckpt.exists():
        resolve_critic_obs_groups_from_checkpoint(init_ckpt, train_cfg, env.num_obs)

    runner = OnPolicyRunner(
        env=env,
        train_cfg=train_cfg,
        device=str(env.device),
    )

    loaded_step = -1
    policy = runner.get_inference_policy(device=str(env.device))
    load_warned = False
    if init_ckpt is not None and init_ckpt.exists():
        try:
            runner.load(str(init_ckpt))
            policy = runner.get_inference_policy(device=str(env.device))
            loaded_step = latest[0] if latest is not None else 0
        except Exception as exc:
            print(f"[LiveViewer] Warning: failed to load initial checkpoint {init_ckpt}: {exc}", file=sys.stderr)

    _update_iteration_display(loaded_step)
    obs = env.get_observations()
    step_count = 0

    try:
        while _viewer_alive():
            step_start = time.perf_counter()
            if step_count % 15 == 0:
                _update_iteration_display(loaded_step)
                candidate = _find_latest_checkpoint(watch_dir)
                if candidate is not None and candidate[0] > loaded_step:
                    try:
                        runner.load(str(candidate[1]))
                        policy = runner.get_inference_policy(device=str(env.device))
                        loaded_step = candidate[0]
                        _update_iteration_display(loaded_step)
                    except Exception as exc:
                        if not load_warned:
                            print(
                                f"[LiveViewer] Warning: failed to reload checkpoint {candidate[1]}: {exc}",
                                file=sys.stderr,
                            )
                            load_warned = True

            with torch.no_grad():
                actions = policy(obs)
            obs, _, _, _ = env.step(actions)
            step_count += 1

            elapsed = time.perf_counter() - step_start
            remain = robot.dt - elapsed
            if remain > 0.0:
                time.sleep(remain)
    except (KeyboardInterrupt, SystemExit):
        pass
    return 0


def main() -> int:
    """PPO による Unitree G1 歩行強化学習トレーニングを実行する．

    Returns
    -------
    int
        終了コード（正常終了時は 0）．
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        choices=VALID_TASKS,
        default="walk",
        help="学習タスク種別（walk または walk_crouch，既定値は walk）",
    )
    parser.add_argument(
        "--robot_model",
        choices=VALID_ROBOT_MODELS,
        default="g1_23dof",
        help="使用する Unitree G1 モデル（g1_23dof または g1_29dof，既定値は g1_23dof）",
    )
    parser.add_argument("--num_envs", type=int, default=None, help="並列環境数（省略時はコンフィグ値を使用）")
    parser.add_argument("--max_iterations", type=int, default=None, help="最大学習イテレーション数（省略時はコンフィグ値を使用）")
    parser.add_argument(
        "-v",
        "--viewer",
        action="store_true",
        help="生成された一時チェックポイントを 1 体のみリアルタイムで Genesis ビューア再生する",
    )
    parser.add_argument("--seed", type=int, default=42, help="乱数シード")
    parser.add_argument("--device", type=str, default="cuda:0", help="実行デバイス（例: cuda:0，cpu）")
    parser.add_argument("--terrain", type=str, default=None, help="地形検証用 YAML 設定パス")
    parser.add_argument("--env_cfg", type=str, default=None, help="環境設定 YAML パス")
    parser.add_argument("--train_cfg", type=str, default=None, help="学習設定 YAML パス")
    parser.add_argument("--robot_cfg", type=str, default=None, help="ロボット設定 YAML パス")
    parser.add_argument("--resume", type=str, default=None, help="再開用モデルチェックポイントパス")
    parser.add_argument("--_live_viewer_watch_dir", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    # 乱数シードの設定
    torch.manual_seed(args.seed)
    np_device = args.device if torch.cuda.is_available() else "cpu"

    project_root = Path(os.environ.get("PIXI_PROJECT_ROOT", Path(__file__).resolve().parent.parent))
    robot_cfg_value = resolve_robot_cfg_path(project_root, args.robot_model, args.robot_cfg)
    default_env_name = "g1_walk_crouch.yaml" if args.task == "walk_crouch" else "g1_walk.yaml"
    default_train_name = "g1_ppo_walk_crouch.yaml" if args.task == "walk_crouch" else "g1_ppo.yaml"
    env_cfg_value = args.env_cfg or str(project_root / "config" / "env" / default_env_name)

    # 学習設定 YAML の読み込み
    train_cfg_path = Path(args.train_cfg) if args.train_cfg else project_root / "config" / "train" / default_train_name
    with train_cfg_path.open(encoding="utf-8") as stream:
        train_cfg: dict[str, Any] = yaml.safe_load(stream)

    if args._live_viewer_watch_dir is not None:
        viewer_resume_path: Path | None = None
        if args.resume:
            viewer_resume_path = Path(args.resume)
            if not viewer_resume_path.is_absolute():
                viewer_resume_path = project_root / viewer_resume_path
        return _run_live_viewer(
            watch_dir=Path(args._live_viewer_watch_dir),
            train_cfg=train_cfg,
            robot_cfg=robot_cfg_value,
            env_cfg=env_cfg_value,
            terrain_cfg=args.terrain,
            device=np_device,
            robot_model=args.robot_model,
            show_viewer=True,
            resume_path=viewer_resume_path,
        )

    max_iterations = args.max_iterations if args.max_iterations is not None else int(train_cfg.get("max_iterations", 1500))

    # ログ出力ディレクトリの準備（既定 experiment_name の場合はモデル別に分離）
    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S")
    raw_exp_name = str(train_cfg.get("experiment_name", "g1_walk"))
    if raw_exp_name in ("g1_walk", "g1_walk_crouch"):
        suffix = "walk_crouch" if raw_exp_name == "g1_walk_crouch" else "walk"
        experiment_name = f"{args.robot_model}_{suffix}"
    else:
        experiment_name = raw_exp_name
    train_cfg["experiment_name"] = experiment_name
    log_dir = project_root / "logs" / experiment_name / timestamp
    log_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_dir = project_root / "logs" / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # 学習側は常にヘッドレス高速実行し，-v 指定時のみ 1 体ライブビューア・サブプロセスを起動
    robot = UnitreeG1(
        config=robot_cfg_value,
        env_cfg=env_cfg_value,
        terrain_cfg=args.terrain,
        num_envs=args.num_envs,
        device=np_device,
        show_viewer=False,
    )

    # robot.env プロパティ経由で rsl_rl 互換の VecEnv を取得
    env = robot.env

    resume_path: Path | None = None
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_absolute():
            resume_path = project_root / resume_path
        resolve_critic_obs_groups_from_checkpoint(resume_path, train_cfg, env.num_obs)

    # OnPolicyRunner の初期化
    runner = OnPolicyRunner(
        env=env,
        train_cfg=train_cfg,
        log_dir=str(log_dir),
        device=str(env.device),
    )

    if resume_path is not None:
        runner.load(str(resume_path))

    viewer_proc: subprocess.Popen[bytes] | None = None
    if args.viewer:
        viewer_cmd = [
            sys.executable,
            "-m",
            "tasks.train",
            "--_live_viewer_watch_dir",
            str(log_dir),
            "--task",
            args.task,
            "--robot_model",
            args.robot_model,
            "--train_cfg",
            str(train_cfg_path),
            "--robot_cfg",
            robot_cfg_value,
            "--env_cfg",
            env_cfg_value,
            "--device",
            np_device,
        ]
        if args.terrain:
            viewer_cmd.extend(["--terrain", args.terrain])
        if resume_path is not None:
            viewer_cmd.extend(["--resume", str(resume_path)])
        viewer_env = os.environ.copy()
        existing_py_path = viewer_env.get("PYTHONPATH", "")
        if str(project_root) not in existing_py_path.split(os.pathsep):
            viewer_env["PYTHONPATH"] = (
                f"{project_root}{os.pathsep}{existing_py_path}" if existing_py_path else str(project_root)
            )
        viewer_proc = subprocess.Popen(viewer_cmd, cwd=str(project_root), env=viewer_env)

    # 学習ループの実行（終了時はライブビューアを確実に停止してゾンビプロセスを防止）
    try:
        runner.learn(num_learning_iterations=max_iterations, init_at_random_ep_len=True)

        # 最終モデルおよび最新モデル（モデル別・汎用双方）の保存
        final_model_path = log_dir / "model_final.pt"
        runner.save(str(final_model_path))

        if args.task == "walk_crouch":
            model_latest_path = checkpoint_dir / f"model_latest_{args.robot_model}_walk_crouch.pt"
            alias_latest_path = checkpoint_dir / "model_latest_walk_crouch.pt"
        else:
            model_latest_path = checkpoint_dir / f"model_latest_{args.robot_model}.pt"
            alias_latest_path = checkpoint_dir / "model_latest.pt"
        shutil.copyfile(final_model_path, model_latest_path)
        shutil.copyfile(final_model_path, alias_latest_path)
    finally:
        if viewer_proc is not None and viewer_proc.poll() is None:
            viewer_proc.terminate()
            try:
                viewer_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                viewer_proc.kill()
                viewer_proc.wait()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
