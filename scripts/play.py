#!/usr/bin/env python3
"""
Policy Evaluation & Interactive Viewer Script for Unitree R1.
Loads trained checkpoint and visualizes locomotion in Genesis World GUI while
logging long-horizon quantitative evaluation metrics (10s/20s survival, drift, saturation)
and diagnosing policy stability over extended rollouts.
"""

import sys
import time
from pathlib import Path

# Ensure repository root is on sys.path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from rsl_rl.runners import OnPolicyRunner

from envs.base_env import quat_rotate_inverse, quat_to_rpy
from envs.unitree_r1_env import UnitreeR1Env


def find_default_checkpoint() -> Path:
    """Find the default or latest available checkpoint file."""
    # 1. Primary target: logs/checkpoints/model_latest.pt
    symlink_path = root_dir / "logs" / "checkpoints" / "model_latest.pt"
    if symlink_path.exists():
        return symlink_path.resolve()

    # 2. Search recursively in logs/
    logs_dir = root_dir / "logs"
    if logs_dir.exists():
        candidates = sorted(
            logs_dir.glob("**/model_*.pt"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            return candidates[0].resolve()

    return symlink_path


def print_diagnostic_report(
    checkpoint_file: Path,
    num_envs: int,
    step_count: int,
    dt: float,
    eval_stats: dict[str, list[float]],
    total_fall_resets: int,
    fall_times: list[float],
    episode_lengths: list[int],
    current_ep_len: torch.Tensor,
    initial_survivors_at_10s: int,
    initial_survivors_at_20s: int,
    recorded_video: Path | None = None,
) -> None:
    """Print comprehensive long-horizon quantitative evaluation and model diagnostic report."""
    total_sim_time = step_count * dt
    all_ep_lens = episode_lengths + [int(x) for x in current_ep_len.tolist()]
    mean_ep_len = sum(all_ep_lens) / max(1, len(all_ep_lens))
    mean_ep_time = mean_ep_len * dt

    print("\n" + "=" * 76)
    print("      UNITREE R1 LONG-HORIZON POLICY DIAGNOSTIC & EVALUATION REPORT      ")
    print("=" * 76)
    print(f"Model Checkpoint : {checkpoint_file}")
    if recorded_video is not None and recorded_video.exists():
        video_size_mb = recorded_video.stat().st_size / (1024 * 1024)
        print(f"Recorded Video   : {recorded_video} ({video_size_mb:.2f} MB)")
    print(f"Evaluation Time  : {total_sim_time:.2f} s ({step_count} simulation steps)")
    print(f"Evaluated Robots : {num_envs} independent vectorized environments")
    print("-" * 76)


    if not eval_stats["lin_vel_error"]:
        print("No evaluation steps were collected.")
        print("=" * 76)
        return

    # 1. Survival Statistics (Core Requirements)
    rate_10s = (initial_survivors_at_10s / num_envs) * 100.0 if total_sim_time >= 10.0 else (
        sum(1 for t in fall_times if t >= 10.0) / num_envs * 100.0
    )
    rate_20s = (initial_survivors_at_20s / num_envs) * 100.0 if total_sim_time >= 20.0 else 0.0

    mean_time_to_fall = sum(fall_times) / max(1, len(fall_times)) if fall_times else total_sim_time

    print("[1] Long-Horizon Survival & Stability Metrics:")
    print(f"    • 10s Survival Rate          : {rate_10s:5.1f}% ({initial_survivors_at_10s}/{num_envs} robots survived >= 10s)")
    print(f"    • 20s Survival Rate          : {rate_20s:5.1f}% ({initial_survivors_at_20s}/{num_envs} robots survived >= 20s)")
    print(f"    • Mean Time to Fall (MTTF)   : {mean_time_to_fall:.2f} s (Total Falls: {total_fall_resets})")
    print(f"    • Mean Episode Duration      : {mean_ep_time:.2f} s ({mean_ep_len:.1f} steps)")

    # 2. Velocity Tracking Performance (Full vs Post-5s)
    n_steps = len(eval_stats["lin_vel_error"])
    step_5s = int(5.0 / dt)
    post_5s_slice = slice(step_5s, n_steps) if n_steps > step_5s else slice(0, n_steps)

    mean_lin_err_all = sum(eval_stats["lin_vel_error"]) / n_steps
    mean_ang_err_all = sum(eval_stats["ang_vel_error"]) / n_steps

    post_5s_lin_errs = eval_stats["lin_vel_error"][post_5s_slice]
    mean_lin_err_post5s = sum(post_5s_lin_errs) / max(1, len(post_5s_lin_errs))

    post_5s_act_lin = eval_stats["actual_lin_vel"][post_5s_slice]
    mean_act_lin_post5s = sum(post_5s_act_lin) / max(1, len(post_5s_act_lin))
    post_5s_cmd_lin = eval_stats["cmd_lin_vel"][post_5s_slice]
    mean_cmd_lin_post5s = sum(post_5s_cmd_lin) / max(1, len(post_5s_cmd_lin))

    print("\n[2] Velocity Tracking & Locomotion Performance:")
    print(f"    • Overall Mean Lin Vel Error : {mean_lin_err_all:.4f} m/s")
    print(f"    • Overall Mean Ang Vel Error : {mean_ang_err_all:.4f} rad/s ({(mean_ang_err_all * 180.0 / 3.14159):.2f} deg/s)")
    print(f"    • [Post-5s] Mean Target Vel  : {mean_cmd_lin_post5s:.4f} m/s")
    print(f"    • [Post-5s] Mean Actual Vel  : {mean_act_lin_post5s:.4f} m/s")
    print(f"    • [Post-5s] Mean Lin Vel Err : {mean_lin_err_post5s:.4f} m/s")

    # 3. Posture & Temporal Degradation Breakdown
    print("\n[3] Temporal Stability & Degradation Analysis:")
    intervals = [("0s - 5s", 0, int(5.0 / dt)), ("5s - 10s", int(5.0 / dt), int(10.0 / dt)), ("10s - 20s", int(10.0 / dt), int(20.0 / dt))]
    print(f"    {'Interval':<12} | {'Roll (deg)':<10} | {'Pitch (deg)':<11} | {'Height (m)':<10} | {'Torque (Nm)':<11} | {'LinErr (m/s)':<12}")
    print("    " + "-" * 72)
    for label, start_idx, end_idx in intervals:
        if start_idx >= n_steps:
            continue
        cur_end = min(end_idx, n_steps)
        sub_roll = sum(eval_stats["roll_abs"][start_idx:cur_end]) / (cur_end - start_idx) * 180.0 / 3.14159
        sub_pitch = sum(eval_stats["pitch_abs"][start_idx:cur_end]) / (cur_end - start_idx) * 180.0 / 3.14159
        sub_h = sum(eval_stats["base_height"][start_idx:cur_end]) / (cur_end - start_idx)
        sub_tau = sum(eval_stats["dof_torques_mean"][start_idx:cur_end]) / (cur_end - start_idx)
        sub_lerr = sum(eval_stats["lin_vel_error"][start_idx:cur_end]) / (cur_end - start_idx)
        print(f"    {label:<12} | {sub_roll:<10.2f} | {sub_pitch:<11.2f} | {sub_h:<10.3f} | {sub_tau:<11.2f} | {sub_lerr:<12.3f}")

    # 4. Actuation and Joint Saturation
    mean_torque = sum(eval_stats["dof_torques_mean"]) / n_steps
    mean_act_rate = sum(eval_stats["action_rate"]) / n_steps
    mean_reward = sum(eval_stats["step_reward"]) / n_steps
    mean_joint_sat = sum(eval_stats["joint_saturation"]) / n_steps * 100.0
    print("\n[4] Actuation Effort & Joint Saturation:")
    print(f"    • Mean Joint Torque Magnitude: {mean_torque:.3f} N·m")
    print(f"    • Mean Action Difference     : {mean_act_rate:.4f} rad/step")
    print(f"    • Mean Joint Saturation Rate : {mean_joint_sat:.2f}% (joints near limit within 5 deg)")
    print(f"    • Mean Step Reward           : {mean_reward:.4f}")

    # 5. Qualitative Assessment
    print("\n[5] Qualitative Assessment & Long-Horizon Verdict:")
    if rate_10s < 30.0 or mean_time_to_fall < 6.0:
        grade = "CRITICAL: 5s Locomotion Collapse (5秒崩壊段階)"
        verdict = (
            f"❌ 10秒生存率が {rate_10s:.1f}%、平均転倒時刻が {mean_time_to_fall:.2f} 秒であり、\n"
            "   5秒前後で姿勢傾きの累積または関節飽和により歩行が崩壊しています。\n"
            "   主な原因: 姿勢復元力不足、早期終了条件の緩さによる崩れ姿勢の許容、あるいは未学習状態です。"
        )
    elif rate_20s < 70.0:
        grade = "MODERATE: Mid-Horizon Sustained (10秒生存・長周期過渡段階)"
        verdict = (
            f"⚠️ 10秒生存率は {rate_10s:.1f}% を達成していますが、20秒生存率は {rate_20s:.1f}% に留まります。\n"
            "   長時系列歩行の持続（エピソード完走）に向けた追加学習と姿勢復元ペナルティの強化が必要です。"
        )
    else:
        grade = "ROBUST: Full-Horizon Stable Locomotion (20秒完走・強靭動的歩行)"
        verdict = (
            f"✅ 10秒生存率 {rate_10s:.1f}%、20秒生存率 {rate_20s:.1f}% を達成！\n"
            f"   5秒以降も平均速度誤差 {mean_lin_err_post5s:.3f} m/s で安定して指令追従を継続しています。"
        )

    print(f"    • Diagnostic Grade: {grade}")
    print(f"    • Evaluation Assessment:\n{verdict}")
    print("=" * 76 + "\n")


@hydra.main(version_base=None, config_path="../config", config_name="config")
def play(cfg: DictConfig) -> None:
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)

    env_cfg = cfg_dict.get("env", {})
    robot_cfg = cfg_dict.get("robot", {})
    train_cfg = cfg_dict.get("train", {})

    # 1. Default to 10 environments unless overridden
    cli_num_envs = cfg.get("num_envs")
    num_envs = int(cli_num_envs) if cli_num_envs is not None else 10
    env_cfg["num_envs"] = num_envs

    # 2. Device determination
    device = str(cfg.get("device", "cuda:0"))
    if not torch.cuda.is_available():
        device = "cpu"

    # 3. Checkpoint resolution
    raw_checkpoint = cfg.get("checkpoint")
    if raw_checkpoint:
        checkpoint_file = Path(raw_checkpoint).resolve()
    else:
        checkpoint_file = find_default_checkpoint()

    # 4. Headless mode determination
    hydra_overrides = []
    if HydraConfig.initialized():
        hydra_overrides = [ov.split("=")[0] for ov in HydraConfig.get().overrides.task]

    if "headless" in hydra_overrides:
        headless = bool(cfg.get("headless", False))
    else:
        headless = False

    # 5. Default max_steps: 1000 steps = 20.0s (dt = 0.02s)
    cli_max_steps = cfg.get("max_steps")
    max_steps = int(cli_max_steps) if cli_max_steps is not None else 1000

    # 6. Video recording configuration
    record = bool(cfg.get("record", False))
    record_dir_cfg = cfg.get("record_dir", "logs/videos")
    record_dir = (root_dir / record_dir_cfg) if not Path(record_dir_cfg).is_absolute() else Path(record_dir_cfg)
    record_filename = cfg.get("record_filename")
    record_fps = cfg.get("record_fps")
    record_fps = int(record_fps) if record_fps is not None else None
    record_follow = bool(cfg.get("record_follow", True))
    record_env_idx = int(cfg.get("record_env_idx", 0))
    record_res = list(cfg.get("record_res", [1280, 720]))

    env_cfg["record"] = record
    env_cfg["record_dir"] = str(record_dir)
    env_cfg["record_fps"] = record_fps
    env_cfg["record_follow"] = record_follow
    env_cfg["record_env_idx"] = record_env_idx
    env_cfg["record_res"] = record_res

    print("=" * 76)
    print("NGS R1 Gym — Policy Playback & Long-Horizon Evaluation (play/eval)")
    print("=" * 76)
    print(f"Device             : {device}")
    print(f"Num Environments   : {num_envs} (vectorized multi-robot evaluation)")
    print(f"Viewer Mode        : {'Headless (Offscreen)' if headless else 'Interactive GUI (Genesis Viewer)'}")
    print(f"Record Video       : {record}")
    if record:
        print(f"Record Output Dir  : {record_dir}")
        print(f"Record Camera      : env_idx={record_env_idx}, res={record_res[0]}x{record_res[1]}, follow={record_follow}")
    print(f"Checkpoint File    : {checkpoint_file}")
    print(f"Evaluation Steps   : {max_steps} steps ({max_steps * 0.02:.1f} seconds)")
    print("=" * 76)


    # Initialize Environment
    env = UnitreeR1Env(
        env_cfg=env_cfg,
        robot_cfg=robot_cfg,
        device=device,
        show_viewer=not headless,
    )

    # Initialize Runner
    runner = OnPolicyRunner(
        env=env,
        train_cfg=train_cfg,
        device=device,
    )

    # Load policy checkpoint
    if checkpoint_file.exists():
        print(f"Loading policy weights from: {checkpoint_file}")
        runner.load(str(checkpoint_file))
        policy = runner.get_inference_policy(device=device)
    else:
        print(f"WARNING: Checkpoint '{checkpoint_file}' not found! Running evaluation with zero actions.")
        policy = None

    obs_dict = env.reset()

    # Query joint limits for saturation check
    dof_limits_lower, dof_limits_upper = env.robot.get_dofs_limit()
    motor_lower = dof_limits_lower[env.motor_dofs].to(device)
    motor_upper = dof_limits_upper[env.motor_dofs].to(device)
    near_limit_threshold = 0.087  # 5 degrees

    # Evaluation accumulators
    eval_stats: dict[str, list[float]] = {
        "lin_vel_error": [],
        "ang_vel_error": [],
        "actual_lin_vel": [],
        "cmd_lin_vel": [],
        "actual_ang_vel": [],
        "cmd_ang_vel": [],
        "base_height": [],
        "roll_abs": [],
        "pitch_abs": [],
        "dof_torques_mean": [],
        "action_rate": [],
        "joint_saturation": [],
        "step_reward": [],
    }
    total_fall_resets = 0
    total_episode_steps = 0
    fall_times: list[float] = []
    episode_lengths: list[int] = []
    current_ep_len = torch.zeros(num_envs, device=device, dtype=torch.long)
    has_fallen = torch.zeros(num_envs, device=device, dtype=torch.bool)
    last_actions_eval = torch.zeros(num_envs, env.num_actions, device=device)

    dt = env.dt
    step_count = 0
    start_time = time.time()
    last_log_time = start_time

    initial_survivors_at_10s = num_envs
    initial_survivors_at_20s = num_envs
    checked_10s = False

    # 7. Start video recording if requested
    video_path: Path | None = None
    if record:
        record_dir.mkdir(parents=True, exist_ok=True)
        if record_filename:
            fn = str(record_filename)
            video_filename = fn if fn.endswith(".mp4") else f"{fn}.mp4"
        else:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            ckpt_stem = checkpoint_file.stem if checkpoint_file.exists() else "zero_policy"
            video_filename = f"eval_{ckpt_stem}_{timestamp}.mp4"
        video_path = record_dir / video_filename
        print(f"[Video Recording] Starting recording to: {video_path}")
        env.start_recording(video_path, fps=record_fps)

    print("\nStarting evaluation loop. Press Ctrl+C in terminal to stop early and view diagnostic report.\n")
    try:

        while True:
            if max_steps is not None and step_count >= max_steps:
                print(f"\nReached max_steps={max_steps} ({max_steps * dt:.1f}s).")
                break

            loop_start = time.time()
            with torch.inference_mode():
                if policy is not None:
                    raw_actions = policy(obs_dict.to(device))
                    actions = torch.clamp(raw_actions, -1.0, 1.0)
                else:
                    actions = torch.zeros(env.num_envs, env.num_actions, device=device)

                act_diff = env.action_scale * torch.mean(torch.abs(actions - last_actions_eval), dim=-1)
                last_actions_eval.copy_(actions)

                obs_dict, rewards, resets, extras = env.step(actions)

            step_count += 1
            current_ep_len += 1
            total_episode_steps += num_envs
            sim_time = step_count * dt

            # 10s survival check
            if sim_time >= 10.0 and not checked_10s:
                initial_survivors_at_10s = int(torch.sum(~has_fallen).item())
                checked_10s = True

            # Compute evaluation step metrics
            with torch.no_grad():
                base_lin_vel_local = quat_rotate_inverse(env.base_quat, env.base_lin_vel)
                base_ang_vel_local = quat_rotate_inverse(env.base_quat, env.base_ang_vel)

                act_lin = torch.norm(base_lin_vel_local[:, :2], dim=-1)
                cmd_lin = torch.norm(env.commands[:, :2], dim=-1)
                act_ang = torch.abs(base_ang_vel_local[:, 2])
                cmd_ang = torch.abs(env.commands[:, 2])

                lin_err = torch.norm(env.commands[:, :2] - base_lin_vel_local[:, :2], dim=-1)
                ang_err = torch.abs(env.commands[:, 2] - base_ang_vel_local[:, 2])

                rpy = quat_to_rpy(env.base_quat)
                roll = torch.abs(rpy[:, 0])
                pitch = torch.abs(rpy[:, 1])
                height = env.base_pos[:, 2]

                torque_mag = torch.mean(torch.abs(env.dof_torques), dim=-1)

                # Joint saturation check (within 5 degrees of limit)
                dist_lower = torch.abs(env.dof_pos - motor_lower.unsqueeze(0))
                dist_upper = torch.abs(motor_upper.unsqueeze(0) - env.dof_pos)
                near_limit = (dist_lower < near_limit_threshold) | (dist_upper < near_limit_threshold)
                sat_rate = torch.mean(near_limit.float(), dim=-1)

                # Falls tracking (resets due to tilt angle or height loss, NOT timeouts)
                reset_ids = torch.nonzero(resets).squeeze(-1)
                if len(reset_ids) > 0:
                    time_outs = extras.get("time_outs", torch.zeros_like(resets))
                    timeout_mask = time_outs[reset_ids]
                    fall_mask = ~timeout_mask
                    falls = reset_ids[fall_mask]
                    if len(falls) > 0:
                        total_fall_resets += len(falls)
                        for fid in falls.tolist():
                            fall_times.append(float(current_ep_len[fid].item() * dt))
                            has_fallen[fid] = True
                    for rid in reset_ids.tolist():
                        episode_lengths.append(int(current_ep_len[rid].item()))
                        current_ep_len[rid] = 0

                # Record averages
                eval_stats["lin_vel_error"].append(float(torch.mean(lin_err).item()))
                eval_stats["ang_vel_error"].append(float(torch.mean(ang_err).item()))
                eval_stats["actual_lin_vel"].append(float(torch.mean(act_lin).item()))
                eval_stats["cmd_lin_vel"].append(float(torch.mean(cmd_lin).item()))
                eval_stats["actual_ang_vel"].append(float(torch.mean(act_ang).item()))
                eval_stats["cmd_ang_vel"].append(float(torch.mean(cmd_ang).item()))
                eval_stats["base_height"].append(float(torch.mean(height).item()))
                eval_stats["roll_abs"].append(float(torch.mean(roll).item()))
                eval_stats["pitch_abs"].append(float(torch.mean(pitch).item()))
                eval_stats["dof_torques_mean"].append(float(torch.mean(torque_mag).item()))
                eval_stats["action_rate"].append(float(torch.mean(act_diff).item()))
                eval_stats["joint_saturation"].append(float(torch.mean(sat_rate).item()))
                eval_stats["step_reward"].append(float(torch.mean(rewards).item()))

            # Periodic status line (every 50 steps = 1.0s)
            now = time.time()
            if now - last_log_time >= 1.0 or step_count % 50 == 0:
                elapsed_sim = step_count * dt
                recent_lin = eval_stats["lin_vel_error"][-1]
                recent_ang = eval_stats["ang_vel_error"][-1]
                recent_act_v = eval_stats["actual_lin_vel"][-1]
                recent_h = eval_stats["base_height"][-1]
                recent_rew = eval_stats["step_reward"][-1]
                recent_sat = eval_stats["joint_saturation"][-1] * 100.0
                print(
                    f"[Step {step_count:04d} | Sim {elapsed_sim:5.1f}s] "
                    f"LinErr: {recent_lin:.3f} m/s (Act: {recent_act_v:.3f}) | "
                    f"AngErr: {recent_ang:.3f} rad/s | "
                    f"Height: {recent_h:.3f} m | "
                    f"Sat: {recent_sat:4.1f}% | "
                    f"Falls: {total_fall_resets:2d} | "
                    f"Rew: {recent_rew:.2f}"
                )
                last_log_time = now

            # Frame rate pacing for GUI viewer
            if not headless:
                elapsed_loop = time.time() - loop_start
                sleep_time = dt - elapsed_loop
                if sleep_time > 0:
                    time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\nEvaluation interrupted by user.")
    finally:
        if record and getattr(env, "is_recording", lambda: False)():
            env.stop_recording()
            if video_path is not None and video_path.exists():
                file_size_mb = video_path.stat().st_size / (1024 * 1024)
                print(f"\n[Video Recording] Evaluation video successfully saved to:\n  -> {video_path} ({file_size_mb:.2f} MB)")

    # 20s survival count
    initial_survivors_at_20s = int(torch.sum(~has_fallen).item())

    # Generate and print Diagnostic Report
    print_diagnostic_report(
        checkpoint_file=checkpoint_file,
        num_envs=num_envs,
        step_count=step_count,
        dt=dt,
        eval_stats=eval_stats,
        total_fall_resets=total_fall_resets,
        fall_times=fall_times,
        episode_lengths=episode_lengths,
        current_ep_len=current_ep_len,
        initial_survivors_at_10s=initial_survivors_at_10s,
        initial_survivors_at_20s=initial_survivors_at_20s,
        recorded_video=video_path,
    )



if __name__ == "__main__":
    play()
