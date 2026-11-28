#!/usr/bin/env python3
"""Unitree G1（23-DOF / 29-DOF）の学習済みポリシー推論・速度追従および全身歩容自然度定量評価エントリポイント．"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from typing import Any

import torch
import yaml
from rsl_rl.runners import OnPolicyRunner

from gym_modules.robot import UnitreeG1, quat_rotate_inverse, quat_to_rpy
from tasks.train import (
    VALID_ROBOT_MODELS,
    VALID_TASKS,
    resolve_critic_obs_groups_from_checkpoint,
    resolve_robot_cfg_path,
)


def main() -> int:
    """学習済みチェックポイントをロードし，Unitree G1 の推論および全 14 項目生体力学定量評価を実行する．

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
        help="評価タスク種別（walk または walk_crouch，既定値は walk）",
    )
    parser.add_argument(
        "--robot_model",
        choices=VALID_ROBOT_MODELS,
        default="g1_23dof",
        help="評価する Unitree G1 モデル（g1_23dof または g1_29dof，既定値は g1_23dof）",
    )
    parser.add_argument(
        "-c",
        "--checkpoint",
        type=str,
        default=None,
        help="モデルチェックポイントパス（省略時はモデル別の最新モデル model_latest_<robot_model>.pt）",
    )
    parser.add_argument("-v", "--viewer", action="store_true", help="Genesis ビューアを表示する")
    parser.add_argument(
        "-r",
        "--record",
        type=str,
        default=None,
        help="評価時の実行結果を録画・保存する動画ファイルパス（例: logs/eval_latest.mp4）",
    )
    parser.add_argument(
        "--command",
        nargs=3,
        type=float,
        default=None,
        help="固定速度コマンド [vx, vy, wz]（例: 0.6 0.0 0.0）",
    )
    parser.add_argument(
        "--height",
        type=float,
        default=None,
        help="固定目標ベース高さコマンド [m]（例: 0.60）",
    )
    parser.add_argument(
        "--pitch",
        type=float,
        default=None,
        help="固定目標骨盤ピッチ角 [rad]（pitch_commands.enabled 時のみ有効）",
    )
    parser.add_argument(
        "--push",
        action="store_true",
        help="評価中に周期的なインパルス外乱プッシュを印加してステップリカバリー挙動を検証する",
    )
    parser.add_argument(
        "--push_vel",
        type=float,
        default=0.35,
        help="評価時プッシュの最大水平速度摂動 [m/s]（既定値は 0.35）",
    )
    parser.add_argument(
        "--push_interval",
        type=float,
        default=3.0,
        help="評価時プッシュの印加周期 [s]（既定値は 3.0）",
    )
    parser.add_argument("--num_envs", type=int, default=1, help="推論・評価時の並列環境数（既定値は 1）")
    parser.add_argument(
        "--camera_env",
        type=int,
        default=None,
        help="カメラ追従・ビューア初期注視対象の環境インデックス（省略時はランダム抽選）",
    )
    parser.add_argument("--steps", type=int, default=500, help="実行推論ステップ数（既定値は 500）")
    parser.add_argument("--no_vectors", action="store_true", help="録画・ビューア時の力・速度ベクトル矢印描画を無効化する")
    parser.add_argument("--device", type=str, default="cuda:0", help="実行デバイス（例: cuda:0，cpu）")
    parser.add_argument("--terrain", type=str, default=None, help="地形検証用 YAML 設定パス")
    parser.add_argument("--env_cfg", type=str, default=None, help="環境設定 YAML パス")
    parser.add_argument("--train_cfg", type=str, default=None, help="学習設定 YAML パス")
    parser.add_argument("--robot_cfg", type=str, default=None, help="ロボット設定 YAML パス")
    args = parser.parse_args()

    project_root = Path(os.environ.get("PIXI_PROJECT_ROOT", Path(__file__).resolve().parent.parent))
    np_device = args.device if torch.cuda.is_available() else "cpu"
    robot_cfg_value = resolve_robot_cfg_path(project_root, args.robot_model, args.robot_cfg)

    # チェックポイントの解決
    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint)
        if not checkpoint_path.is_absolute():
            checkpoint_path = project_root / checkpoint_path
    elif args.task == "walk_crouch":
        model_specific_ckpt = project_root / "logs" / "checkpoints" / f"model_latest_{args.robot_model}_walk_crouch.pt"
        fallback_ckpt = project_root / "logs" / "checkpoints" / "model_latest_walk_crouch.pt"
        checkpoint_path = model_specific_ckpt if model_specific_ckpt.exists() else fallback_ckpt
    else:
        model_specific_ckpt = project_root / "logs" / "checkpoints" / f"model_latest_{args.robot_model}.pt"
        fallback_ckpt = project_root / "logs" / "checkpoints" / "model_latest.pt"
        checkpoint_path = model_specific_ckpt if model_specific_ckpt.exists() else fallback_ckpt

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    # 環境・学習設定 YAML の読み込み
    default_env_name = "g1_walk_crouch.yaml" if args.task == "walk_crouch" else "g1_walk.yaml"
    default_train_name = "g1_ppo_walk_crouch.yaml" if args.task == "walk_crouch" else "g1_ppo.yaml"
    env_cfg_value = args.env_cfg or str(project_root / "config" / "env" / default_env_name)
    train_cfg_path = Path(args.train_cfg) if args.train_cfg else project_root / "config" / "train" / default_train_name
    with train_cfg_path.open(encoding="utf-8") as stream:
        train_cfg: dict[str, Any] = yaml.safe_load(stream)

    record_path = args.record

    # UnitreeG1 による強化学習並列環境の初期化（通常評価時は外乱プッシュを無効化）
    robot = UnitreeG1(
        config=robot_cfg_value,
        env_cfg=env_cfg_value,
        terrain_cfg=args.terrain,
        num_envs=args.num_envs,
        device=np_device,
        show_viewer=args.viewer,
        record=bool(record_path),
        camera_env_idx=args.camera_env,
    )
    if robot.num_envs > 1:
        print(f"Camera target environment: {robot.camera_env_idx} / {robot.num_envs}")
    robot.enable_push = False
    robot.enable_debug_vectors = (bool(record_path) or args.viewer) and (not args.no_vectors)
    env = robot.env

    # 固定速度・高さ・骨盤ピッチコマンドが指定された場合は設定して観測履歴を即時同期
    if args.command is not None:
        env.set_fixed_command(args.command)
    if args.height is not None:
        env.set_fixed_height(args.height)
    if args.pitch is not None:
        if not env.enable_pitch_cmd:
            raise ValueError("--pitch is only valid when pitch_commands.enabled is True.")
        env.set_fixed_pitch(args.pitch)

    # --push が指定された場合は評価中の周期的インパルス外乱プッシュを有効化
    if args.push:
        env.enable_eval_push(max_vel_xy=args.push_vel, interval_s=args.push_interval)

    # 録画開始
    out_video_path: Path | None = None
    if record_path:
        out_video_path = Path(record_path)
        if not out_video_path.is_absolute():
            out_video_path = project_root / out_video_path
        fps = round(1.0 / robot.dt)
        robot.start_recording(out_video_path, fps=fps)

    # 旧形式（対称観測）チェックポイント読み込み時の後方互換 obs_groups 調整
    resolve_critic_obs_groups_from_checkpoint(checkpoint_path, train_cfg, env.num_obs)

    # Runner の構築とモデルのロード
    runner = OnPolicyRunner(
        env=env,
        train_cfg=train_cfg,
        device=str(env.device),
    )
    runner.load(str(checkpoint_path))

    # 推論ポリシー関数の取得
    policy = runner.get_inference_policy(device=str(env.device))

    obs = env.get_observations()
    total_reward = 0.0
    fall_down_count = 0
    excess_tilt_count = 0
    fall_count = 0

    cmd_vel_history: list[torch.Tensor] = []
    meas_vel_history: list[torch.Tensor] = []
    rpy_deg_history: list[torch.Tensor] = []
    torso_rpy_deg_history: list[torch.Tensor] = []
    dof_pos_history: list[torch.Tensor] = []
    dof_vel_history: list[torch.Tensor] = []
    dof_err_sq_history: list[torch.Tensor] = []
    feet_sep_history: list[torch.Tensor] = []
    feet_clear_history: list[torch.Tensor] = []
    foot_tilt_history: list[torch.Tensor] = []
    feet_force_history: list[torch.Tensor] = []
    speed_mag_history: list[torch.Tensor] = []
    cmd_height_history: list[torch.Tensor] = []
    meas_height_history: list[torch.Tensor] = []
    height_err_history: list[torch.Tensor] = []
    cmd_pitch_history: list[torch.Tensor] = []
    meas_pitch_history: list[torch.Tensor] = []
    pitch_err_history: list[torch.Tensor] = []

    for _step in range(args.steps):
        with torch.no_grad():
            actions = policy(obs)
        obs, rew, reset, extras = env.step(actions)
        total_reward += torch.mean(rew).item()
        step_fall_down = extras.get("fall_down", torch.zeros_like(reset))
        step_excess_tilt = extras.get("excess_tilt", torch.zeros_like(reset))
        fall_down_count += int(torch.sum(step_fall_down).item())
        excess_tilt_count += int(torch.sum(step_excess_tilt).item())
        fall_count += int(torch.sum(step_fall_down | step_excess_tilt).item())

        # リセットおよび外乱印加前の純粋な局所速度・姿勢・関節偏差・生体力学テレメトリを収集
        cmd_step = extras.get("cmd_vel", env.commands).detach()
        lin_local = extras.get(
            "base_lin_vel_local",
            quat_rotate_inverse(env.base_quat, env.base_lin_vel),
        ).detach()
        ang_local = extras.get(
            "base_ang_vel_local",
            quat_rotate_inverse(env.base_quat, env.base_ang_vel),
        ).detach()
        rpy_deg = extras.get(
            "base_rpy_deg",
            quat_to_rpy(env.base_quat) * (180.0 / math.pi),
        ).detach()
        torso_rpy_deg = extras.get(
            "torso_rpy_deg",
            quat_to_rpy(getattr(env, "torso_quat", env.base_quat)) * (180.0 / math.pi),
        ).detach()
        dof_pos_step = extras.get("dof_pos", env.dof_pos).detach()
        dof_vel_step = extras.get("dof_vel", env.dof_vel).detach()
        dof_err = extras.get(
            "dof_pos_err",
            env.dof_pos - env.default_dof_pos.unsqueeze(0),
        ).detach()
        feet_diff_local = extras.get(
            "feet_diff_local",
            quat_rotate_inverse(env.base_quat, env.feet_pos[:, 0, :] - env.feet_pos[:, 1, :]),
        ).detach()
        feet_clear_z = extras.get(
            "feet_clear_z",
            env.feet_pos[:, :, 2] - env.foot_height_offset,
        ).detach()
        feet_force_norm = extras.get(
            "feet_contact_force_norm",
            torch.norm(env.feet_contact_forces, dim=-1),
        ).detach()
        if "foot_tilt_deg" in extras:
            foot_tilt_deg = extras["foot_tilt_deg"].detach()
        else:
            f_rpy_l = quat_to_rpy(env.feet_quat[:, 0, :])
            f_rpy_r = quat_to_rpy(env.feet_quat[:, 1, :])
            foot_tilt_deg = 0.5 * (
                torch.sqrt(torch.square(f_rpy_l[:, 0]) + torch.square(f_rpy_l[:, 1]))
                + torch.sqrt(torch.square(f_rpy_r[:, 0]) + torch.square(f_rpy_r[:, 1]))
            ) * (180.0 / math.pi)

        meas_step = torch.stack([lin_local[:, 0], lin_local[:, 1], ang_local[:, 2]], dim=-1)
        cmd_vel_history.append(cmd_step.mean(dim=0))
        meas_vel_history.append(meas_step.mean(dim=0))
        rpy_deg_history.append(rpy_deg.mean(dim=0))
        torso_rpy_deg_history.append(torso_rpy_deg.mean(dim=0))
        dof_pos_history.append(dof_pos_step.mean(dim=0))
        dof_vel_history.append(torch.max(torch.abs(dof_vel_step), dim=0).values)
        dof_err_sq_history.append(torch.mean(torch.square(dof_err), dim=-1).mean(dim=0))
        feet_sep_history.append(torch.abs(feet_diff_local[:, :2]).mean(dim=0))
        feet_clear_history.append(feet_clear_z.mean(dim=0))
        foot_tilt_history.append(foot_tilt_deg.mean(dim=0))
        feet_force_history.append(feet_force_norm.mean(dim=0))
        speed_mag_history.append(torch.norm(lin_local[:, :2], dim=-1).mean(dim=0))
        if "cmd_height" in extras and "base_height_m" in extras and "height_err_m" in extras:
            cmd_height_history.append(extras["cmd_height"].detach().mean())
            meas_height_history.append(extras["base_height_m"].detach().mean())
            height_err_history.append(torch.square(extras["height_err_m"].detach()).mean())
        if "cmd_pitch" in extras and "pelvis_pitch_rad" in extras and "pitch_err_rad" in extras:
            cmd_pitch_history.append(extras["cmd_pitch"].detach().mean())
            meas_pitch_history.append(extras["pelvis_pitch_rad"].detach().mean())
            pitch_err_history.append(torch.square(extras["pitch_err_rad"].detach()).mean())

    # 録画停止
    if record_path and out_video_path is not None:
        robot.stop_recording()
        size_kb = out_video_path.stat().st_size / 1024.0 if out_video_path.exists() else 0.0
        print(f"Recorded evaluation video saved to: {out_video_path} ({size_kb:.1f} KB)")

    cmd_stack = torch.stack(cmd_vel_history, dim=0)
    meas_stack = torch.stack(meas_vel_history, dim=0)
    rpy_stack = torch.stack(rpy_deg_history, dim=0)
    torso_rpy_stack = torch.stack(torso_rpy_deg_history, dim=0)
    dof_pos_stack = torch.stack(dof_pos_history, dim=0)
    dof_vel_stack = torch.stack(dof_vel_history, dim=0)
    dof_err_sq_stack = torch.stack(dof_err_sq_history, dim=0)
    feet_sep_stack = torch.stack(feet_sep_history, dim=0)
    feet_clear_stack = torch.stack(feet_clear_history, dim=0)
    foot_tilt_stack = torch.stack(foot_tilt_history, dim=0)
    feet_force_stack = torch.stack(feet_force_history, dim=0)
    speed_mag_stack = torch.stack(speed_mag_history, dim=0)

    target_mean = cmd_stack.mean(dim=0).cpu().tolist()
    meas_mean = meas_stack.mean(dim=0).cpu().tolist()
    rpy_mean = rpy_stack.mean(dim=0).cpu().tolist()
    torso_rpy_mean = torso_rpy_stack.mean(dim=0).cpu().tolist()
    torso_rpy_abs_max = torch.max(torch.abs(torso_rpy_stack), dim=0).values.cpu().tolist()
    feet_sep_mean = feet_sep_stack.mean(dim=0).cpu().tolist()
    peak_clear_lr = feet_clear_stack.max(dim=0).values.cpu().tolist()
    mean_foot_tilt_deg = float(foot_tilt_stack.mean().item())
    final_yaw_deg = float(rpy_stack[-1, 2].item())
    peak_force_lr = feet_force_stack.max(dim=0).values.cpu().tolist()
    p95_force_lr = torch.quantile(feet_force_stack, 0.95, dim=0).cpu().tolist()
    mean_speed_mag = float(speed_mag_stack.mean().item())
    max_joint_vel = float(torch.max(dof_vel_stack).item())

    jnames = list(env.joint_names)

    def _joint_mean_deg(jname: str) -> float:
        if jname in jnames:
            idx = jnames.index(jname)
            return float(dof_pos_stack[:, idx].mean().item() * (180.0 / math.pi))
        return 0.0

    waist_roll_deg = _joint_mean_deg("waist_roll_joint")
    waist_pitch_deg = _joint_mean_deg("waist_pitch_joint")
    waist_yaw_deg = _joint_mean_deg("waist_yaw_joint")
    l_hip_yaw_deg = _joint_mean_deg("left_hip_yaw_joint")
    r_hip_yaw_deg = _joint_mean_deg("right_hip_yaw_joint")

    lin_err_sq = torch.sum(torch.square(meas_stack[:, :2] - cmd_stack[:, :2]), dim=-1)
    ang_err_sq = torch.square(meas_stack[:, 2] - cmd_stack[:, 2])

    rmse_v_xy = float(torch.sqrt(torch.mean(lin_err_sq)).item())
    rmse_w_z = float(torch.sqrt(torch.mean(ang_err_sq)).item())
    rmse_qpos = float(torch.sqrt(torch.mean(dof_err_sq_stack)).item())
    tracking_sigma_v = float(env.reward_weights.get("tracking_sigma_v", 0.25))
    tracking_sigma_w = float(env.reward_weights.get("tracking_sigma_w", 0.50))
    tracking_rate_pct = float(torch.mean(torch.exp(-lin_err_sq / tracking_sigma_v)).item() * 100.0)
    ang_tracking_rate_pct = float(torch.mean(torch.exp(-ang_err_sq / tracking_sigma_w)).item() * 100.0)

    mean_reward = total_reward / args.steps
    print("=" * 72)
    print(f"Evaluation Telemetry Summary [{args.robot_model}] ({args.steps} steps @ {round(1.0 / robot.dt)} Hz)")
    print("-" * 72)
    print(f"  1. Target Command     [vx*, vy*, wz*]     : [{target_mean[0]:+7.4f}, {target_mean[1]:+7.4f}, {target_mean[2]:+7.4f}]")
    print(f"  2. Measured Mean Vel  [vx,  vy,  wz ]     : [{meas_mean[0]:+7.4f}, {meas_mean[1]:+7.4f}, {meas_mean[2]:+7.4f}]")
    print(f"  3. Linear Vel RMSE (xy)        [m/s]      : {rmse_v_xy:.4f}")
    print(f"  4. Angular Vel RMSE (yaw)     [rad/s]     : {rmse_w_z:.4f}")
    print(f"  5. Linear Vel Tracking Rate     [%]       : {tracking_rate_pct:.2f}%")
    print(f"  6. Mean Pelvis RPY [r, p, y]   [deg]      : [{rpy_mean[0]:+7.3f}, {rpy_mean[1]:+7.3f}, {rpy_mean[2]:+7.3f}]")
    print(f"     Mean Torso  RPY [r, p, y]   [deg]      : [{torso_rpy_mean[0]:+7.3f}, {torso_rpy_mean[1]:+7.3f}, {torso_rpy_mean[2]:+7.3f}] (|max|=[{torso_rpy_abs_max[0]:.2f}, {torso_rpy_abs_max[1]:.2f}])")
    print(f"  7. Joint Pos Error vs qpos RMSE [rad]     : {rmse_qpos:.4f} (max|dq|={max_joint_vel:.2f} rad/s)")
    print(
        f"     Waist/HipYaw Mean [wR,wP,wY,lHY,rHY]  : [{waist_roll_deg:+6.2f}, {waist_pitch_deg:+6.2f}, {waist_yaw_deg:+6.2f}, {l_hip_yaw_deg:+6.2f}, {r_hip_yaw_deg:+6.2f}] deg"
    )
    print(f"  8. Angular Vel Tracking Rate    [%]       : {ang_tracking_rate_pct:.2f}%")
    print(f"  9. Mean Foot Separation [|dx|, |dy|] [m]  : [{feet_sep_mean[0]:.4f}, {feet_sep_mean[1]:.4f}]")
    print(f" 10. Peak Swing Foot Clearance [L, R] [m]   : [{peak_clear_lr[0]:.4f}, {peak_clear_lr[1]:.4f}]")
    print(f" 11. Mean Foot Tilt Error (Roll/Pitch)[deg] : {mean_foot_tilt_deg:.3f}")
    print(f" 12. Final Yaw Drift             [deg]      : {final_yaw_deg:+7.3f}")
    print(f" 13. Peak / P95 Foot Force [L,R] [N]        : Peak [{peak_force_lr[0]:.1f}, {peak_force_lr[1]:.1f}] | P95 [{p95_force_lr[0]:.1f}, {p95_force_lr[1]:.1f}]")
    print(f" 14. Mean Horizontal Speed |v_xy| [m/s]     : {mean_speed_mag:.4f}")
    if height_err_history:
        target_h_mean = float(torch.stack(cmd_height_history).mean().item())
        meas_h_mean = float(torch.stack(meas_height_history).mean().item())
        rmse_h = float(torch.sqrt(torch.stack(height_err_history).mean()).item())
        print(f" 15. Height Target/Meas [m] (RMSE)          : {target_h_mean:.4f} / {meas_h_mean:.4f} (RMSE={rmse_h:.4f} m)")
    if pitch_err_history:
        target_p_mean = float(torch.stack(cmd_pitch_history).mean().item())
        meas_p_mean = float(torch.stack(meas_pitch_history).mean().item())
        rmse_p = float(torch.sqrt(torch.stack(pitch_err_history).mean()).item())
        print(
            f" 16. Pelvis Pitch Tgt/Meas [rad] (RMSE)     : {target_p_mean:+.4f} / {meas_p_mean:+.4f} (RMSE={rmse_p:.4f} rad)"
        )
    print("-" * 72)
    print(f"  Mean step reward                          : {mean_reward:.4f}")
    print(f"  Total falls recorded                      : {fall_count} (fall_down={fall_down_count}, excess_tilt={excess_tilt_count})")
    print("=" * 72)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
