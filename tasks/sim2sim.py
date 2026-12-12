#!/usr/bin/env python3
"""Genesis 学習済み Unitree G1 ポリシーを単一プロセス MuJoCo 上で直接評価・テレオペ操縦する Sim2Sim タスク．"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

# ヘッドレス録画のみの場合は mujoco import 前に EGL を既定設定
if ("-r" in sys.argv or "--record" in sys.argv) and not (
    "-v" in sys.argv or "--viewer" in sys.argv or "--teleop" in sys.argv
):
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch
import yaml

from gym_modules.sim2sim_policy import (
    ElasticBand,
    G1Sim2SimController,
    TeleopCommandState,
    load_actor_policy,
    quat_to_rpy_np,
    resolve_band_body_id,
)

VALID_G1_MODELS = ("g1_23dof", "g1_29dof")
VALID_TASKS = ("walk", "walk_crouch")


def _resolve_path(project_root: Path, raw_path: str) -> Path:
    path = Path(raw_path).expanduser()
    return path if path.is_absolute() else (project_root / path)


def _resolve_pelvis_body_id(mj_model: mujoco.MjModel) -> int:
    """カメラ追従中心とするロボット骨盤（``pelvis``）ボディ ID を解決する．"""
    for bname in ("pelvis", "torso_link", "base_link"):
        bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, bname)
        if bid > 0:
            return int(bid)
    return 1


def _init_pelvis_tracking_camera(
    mj_model: mujoco.MjModel,
    distance: float = 2.6,
    azimuth: float = 135.0,
    elevation: float = -18.0,
) -> mujoco.MjvCamera:
    """``pelvis`` ボディ中心で追従・回転・ズームする MuJoCo トラッキングカメラを初期化する．"""
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = _resolve_pelvis_body_id(mj_model)
    cam.fixedcamid = -1
    cam.distance = float(distance)
    cam.azimuth = float(azimuth)
    cam.elevation = float(elevation)
    return cam


def _update_tracking_camera(cam: mujoco.MjvCamera, base_pos: np.ndarray, free_cam: bool = True) -> None:
    if free_cam and cam.type == mujoco.mjtCamera.mjCAMERA_FREE:
        cam.lookat[0] = float(base_pos[0])
        cam.lookat[1] = float(base_pos[1])
        cam.lookat[2] = float(base_pos[2])


def _print_summary(
    robot_model: str,
    steps: int,
    control_dt: float,
    cmd_hist: list[np.ndarray],
    meas_hist: list[np.ndarray],
    rpy_deg_hist: list[np.ndarray],
    height_hist: list[float],
    fall_count: int,
    teleop_aborted: bool = False,
    sim_time: float | None = None,
    target_height_hist: list[float] | None = None,
) -> None:
    if steps <= 0:
        print(
            f"Sim2Sim [{robot_model}] finished before policy steps (sim_time={sim_time or 0.0:.2f}s, "
            f"teleop_emergency_stop={teleop_aborted})."
        )
        return

    cmd_arr = np.stack(cmd_hist, axis=0)
    meas_arr = np.stack(meas_hist, axis=0)
    rpy_arr = np.stack(rpy_deg_hist, axis=0)
    height_arr = np.asarray(height_hist, dtype=np.float64)

    target_mean = cmd_arr.mean(axis=0)
    meas_mean = meas_arr.mean(axis=0)
    lin_err_sq = np.sum((meas_arr[:, :2] - cmd_arr[:, :2]) ** 2, axis=-1)
    ang_err_sq = (meas_arr[:, 2] - cmd_arr[:, 2]) ** 2
    rmse_xy = float(np.sqrt(np.mean(lin_err_sq)))
    rmse_wz = float(np.sqrt(np.mean(ang_err_sq)))
    track_lin_pct = float(np.mean(np.exp(-lin_err_sq / 0.25)) * 100.0)
    track_ang_pct = float(np.mean(np.exp(-ang_err_sq / 0.50)) * 100.0)
    mean_rpy = rpy_arr.mean(axis=0)
    mean_h = float(height_arr.mean())
    min_h = float(height_arr.min())

    print("=" * 72)
    print(f"MuJoCo Sim2Sim Summary [{robot_model}] ({steps} steps @ {round(1.0 / control_dt)} Hz)")
    print("-" * 72)
    print(f"  1. Target Command     [vx*, vy*, wz*] : [{target_mean[0]:+7.4f}, {target_mean[1]:+7.4f}, {target_mean[2]:+7.4f}]")
    print(f"  2. Measured Mean Vel  [vx,  vy,  wz ] : [{meas_mean[0]:+7.4f}, {meas_mean[1]:+7.4f}, {meas_mean[2]:+7.4f}]")
    print(f"  3. Linear Vel RMSE (xy)        [m/s]  : {rmse_xy:.4f}")
    print(f"  4. Angular Vel RMSE (yaw)    [rad/s]  : {rmse_wz:.4f}")
    print(f"  5. Linear Vel Tracking Rate     [%]   : {track_lin_pct:.2f}%")
    print(f"  6. Angular Vel Tracking Rate    [%]   : {track_ang_pct:.2f}%")
    print(f"  7. Mean Pelvis RPY [r, p, y]   [deg]  : [{mean_rpy[0]:+7.3f}, {mean_rpy[1]:+7.3f}, {mean_rpy[2]:+7.3f}]")
    print(f"  8. Pelvis Height [mean, min]    [m]   : [{mean_h:.4f}, {min_h:.4f}]")
    if target_height_hist:
        tgt_h_arr = np.asarray(target_height_hist, dtype=np.float64)
        rmse_h = float(np.sqrt(np.mean((height_arr - tgt_h_arr) ** 2)))
        print(f"     Target Height [mean] (RMSE)  [m]   : {float(tgt_h_arr.mean()):.4f} (RMSE={rmse_h:.4f})")
    print(f"  9. Falls (low_h or tilt)              : {fall_count}")
    if teleop_aborted:
        print("  Note: Terminated via Teleop Emergency Stop (X).")
    print("=" * 72)


def _run_teleop_glfw(
    robot_model: str,
    mj_model: mujoco.MjModel,
    mj_data: mujoco.MjData,
    controller: G1Sim2SimController,
    policy: torch.nn.Module,
    device: torch.device,
    sim_dt: float,
    decimation: int,
    duration: float,
    record_path: Path | None,
    initial_height: float | None = None,
    height_rate: float = 0.15,
    headless_test: bool = False,
) -> tuple[int, list[np.ndarray], list[np.ndarray], list[np.ndarray], list[float], list[float], int, bool]:
    """専用 GLFW ウィンドウ上で押し続け操縦（--teleop）とレンダリング・任意録画を実行する．"""
    glfw = mujoco.glfw.glfw
    if not glfw.init():
        raise RuntimeError("Failed to initialize GLFW for --teleop window.")

    width, height = 1280, 720
    if headless_test:
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
    window = glfw.create_window(
        width,
        height,
        f"Unitree G1 ({robot_model}) Sim2Sim Teleop (P: Start/Pause, Up/Down: Height, Left/Right: Pitch, I: Reset Pose, X: E-Stop)",
        None,
        None,
    )
    if not window:
        glfw.terminate()
        raise RuntimeError("Failed to create GLFW window for --teleop.")

    glfw.make_context_current(window)
    glfw.swap_interval(1)

    opt = mujoco.MjvOption()
    scn = mujoco.MjvScene(mj_model, maxgeom=4000)
    ctx = mujoco.MjrContext(mj_model, mujoco.mjtFontScale.mjFONTSCALE_150)
    cam = _init_pelvis_tracking_camera(mj_model, distance=2.6)

    teleop = TeleopCommandState.from_env_cfg(
        controller.env_cfg,
        policy_active=False,
        emergency_stop=False,
        initial_height=initial_height if controller.enable_height_cmd else None,
        height_rate=height_rate,
    )
    teleop.enable_height_cmd = bool(controller.enable_height_cmd)
    teleop.enable_pitch_cmd = bool(controller.enable_pitch_cmd)
    band = ElasticBand(enable=True)
    band_body_id = resolve_band_body_id(mj_model)
    mouse_state = {"left": False, "middle": False, "right": False, "x": 0.0, "y": 0.0}

    poll_keymap = {
        "w": glfw.KEY_W,
        "a": glfw.KEY_A,
        "s": glfw.KEY_S,
        "d": glfw.KEY_D,
        "q": glfw.KEY_Q,
        "e": glfw.KEY_E,
        "r": glfw.KEY_R,
        "f": glfw.KEY_F,
        "up": glfw.KEY_UP,
        "down": glfw.KEY_DOWN,
        "left": glfw.KEY_LEFT,
        "right": glfw.KEY_RIGHT,
    }

    show_overlay = record_path is None

    def on_key(_win: Any, key: int, _scancode: int, action: int, _mods: int) -> None:
        nonlocal show_overlay
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_P:
            teleop.toggle_policy()
        elif key == glfw.KEY_I:
            teleop.reset_pose()
        elif key == glfw.KEY_H:
            show_overlay = not show_overlay
        elif key == glfw.KEY_X:
            teleop.trigger_emergency_stop()
        elif key in (glfw.KEY_7, glfw.KEY_8, glfw.KEY_9, glfw.KEY_KP_7, glfw.KEY_KP_8, glfw.KEY_KP_9):
            band.key_callback(key)

    def on_mouse_button(win: Any, button: int, action: int, _mods: int) -> None:
        pressed = action == glfw.PRESS
        if button == glfw.MOUSE_BUTTON_LEFT:
            mouse_state["left"] = pressed
        elif button == glfw.MOUSE_BUTTON_MIDDLE:
            mouse_state["middle"] = pressed
        elif button == glfw.MOUSE_BUTTON_RIGHT:
            mouse_state["right"] = pressed
        x, y = glfw.get_cursor_pos(win)
        mouse_state["x"], mouse_state["y"] = float(x), float(y)

    def on_cursor_pos(win: Any, xpos: float, ypos: float) -> None:
        dx = float(xpos) - mouse_state["x"]
        dy = float(ypos) - mouse_state["y"]
        mouse_state["x"], mouse_state["y"] = float(xpos), float(ypos)
        if not (mouse_state["left"] or mouse_state["middle"] or mouse_state["right"]):
            return
        win_w, win_h = glfw.get_window_size(win)
        if win_h <= 0:
            return
        shift = (glfw.get_key(win, glfw.KEY_LEFT_SHIFT) == glfw.PRESS) or (
            glfw.get_key(win, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS
        )
        if mouse_state["right"]:
            action_cam = mujoco.mjtMouse.mjMOUSE_MOVE_H if shift else mujoco.mjtMouse.mjMOUSE_MOVE_V
        elif mouse_state["left"]:
            action_cam = mujoco.mjtMouse.mjMOUSE_ROTATE_H if shift else mujoco.mjtMouse.mjMOUSE_ROTATE_V
        else:
            action_cam = mujoco.mjtMouse.mjMOUSE_ZOOM
        mujoco.mjv_moveCamera(mj_model, action_cam, dx / win_h, dy / win_h, cam)

    def on_scroll(_win: Any, _xoff: float, yoff: float) -> None:
        mujoco.mjv_moveCamera(mj_model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0.0, -0.05 * float(yoff), cam)

    glfw.set_key_callback(window, on_key)
    glfw.set_mouse_button_callback(window, on_mouse_button)
    glfw.set_cursor_pos_callback(window, on_cursor_pos)
    glfw.set_scroll_callback(window, on_scroll)

    writer = None
    if record_path is not None:
        import imageio.v2 as imageio

        record_path.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(str(record_path), fps=round(1.0 / (sim_dt * decimation)))

    control_dt = sim_dt * decimation
    policy_steps = 0
    cmd_hist: list[np.ndarray] = []
    meas_hist: list[np.ndarray] = []
    rpy_deg_hist: list[np.ndarray] = []
    height_hist: list[float] = []
    target_height_hist: list[float] = []
    fall_count = 0
    term_cfg = controller.env_cfg.get("termination", {})
    default_z_thresh = 0.38 if controller.enable_height_cmd else 0.50
    min_safe_h = float(term_cfg.get("min_base_height", default_z_thresh))
    current_cmd = np.zeros(3, dtype=np.float64)
    start_wall = time.perf_counter()

    try:
        while not glfw.window_should_close(window):
            tick_start = time.perf_counter()
            glfw.poll_events()

            if teleop.emergency_stop:
                break
            if duration > 0.0 and (time.perf_counter() - start_wall) >= duration:
                break

            held = {name for name, kcode in poll_keymap.items() if glfw.get_key(window, kcode) == glfw.PRESS}
            if "up" in held:
                held.add("u")
            if "down" in held:
                held.add("j")
            current_cmd = teleop.update(held, control_dt)
            current_height = teleop.target_height
            target_p = float(teleop.target_pitch) if controller.enable_pitch_cmd else 0.0

            if teleop.policy_active:
                controller.push_next_observation(
                    mj_data,
                    current_cmd,
                    target_height=current_height,
                    target_pitch=target_p,
                )
                controller.infer_action(
                    policy,
                    device,
                    current_cmd,
                    control_dt,
                    target_height=current_height,
                    target_pitch=target_p,
                )
            else:
                controller.target_dof_pos[:] = controller.default_dof_pos
                controller.last_actions.fill(0.0)
                controller.gait_phase = 0.0
                controller.push_next_observation(
                    mj_data,
                    np.zeros(3, dtype=np.float64),
                    target_height=current_height,
                    target_pitch=target_p,
                )

            # ポリシー未起動・一時停止中も吊り下げバネ＋PD姿勢保持で物理時間を常時進行
            for _ in range(decimation):
                controller.apply_pd_control(mj_data)
                band.apply_to_data(mj_data, band_body_id)
                mujoco.mj_step(mj_model, mj_data)

            base_pos, base_quat, local_lin_vel, local_ang_vel = controller.read_base_state(mj_data)
            if teleop.policy_active:
                rpy_deg = quat_to_rpy_np(base_quat) * (180.0 / math.pi)
                cmd_hist.append(current_cmd.copy())
                meas_hist.append(np.array([local_lin_vel[0], local_lin_vel[1], local_ang_vel[2]], dtype=np.float64))
                rpy_deg_hist.append(rpy_deg)
                height_hist.append(float(base_pos[2]))
                if current_height is not None:
                    target_height_hist.append(float(current_height))
                rel_pitch_deg = abs(float(rpy_deg[1]) - math.degrees(target_p))
                if (
                    float(base_pos[2]) < min_safe_h
                    or abs(float(rpy_deg[0])) > 40.0
                    or rel_pitch_deg > 40.0
                    or abs(float(rpy_deg[1])) > 70.0
                ):
                    fall_count += 1
                policy_steps += 1

            _update_tracking_camera(cam, base_pos, free_cam=True)
            fb_w, fb_h = glfw.get_framebuffer_size(window)
            viewport = mujoco.MjrRect(0, 0, fb_w, fb_h)
            mujoco.mjv_updateScene(mj_model, mj_data, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
            mujoco.mjr_render(viewport, scn, ctx)

            status_str = "RUNNING" if teleop.policy_active else "PAUSED (Press P to Start)"
            hang_str = f"ON (len={band.length:.2f} m)" if band.enable else "OFF"
            tgt_h_val = float(current_height if current_height is not None else controller.nominal_base_height)
            deep_tag = (
                " [DEEP CROUCH: VEL LOCKED]"
                if (controller.enable_height_cmd and tgt_h_val < (teleop.walk_min_height - 1e-4))
                else ""
            )
            height_str = (
                f"{tgt_h_val:.3f} m / {float(base_pos[2]):.3f} m{deep_tag}"
                if controller.enable_height_cmd
                else f"-- / {float(base_pos[2]):.3f} m"
            )
            meas_rpy_deg = quat_to_rpy_np(base_quat) * (180.0 / math.pi)
            pitch_str = (
                f"{target_p:+.2f} rad ({math.degrees(target_p):+.1f} deg) / {meas_rpy_deg[1]:+.1f} deg"
                if controller.enable_pitch_cmd
                else f"-- / {meas_rpy_deg[1]:+.1f} deg"
            )
            left_col = (
                "Model / Policy\n"
                "Hang (9) / SimTime\n"
                "Command [vx, vy, wz]\n"
                "Speed [fwd/bwd/lat/yaw]\n"
                "Meas [vx, vy, wz]\n"
                "Target / Meas Height\n"
                "Target / Meas Pitch (Left/Right/T/G/Y)\n"
                "Crouch Keys"
            )
            right_col = (
                f"{robot_model} | {status_str}\n"
                f"{hang_str} | {float(mj_data.time):.2f} s\n"
                f"[{current_cmd[0]:+.2f}, {current_cmd[1]:+.2f}, {current_cmd[2]:+.2f}]\n"
                f"[{teleop.fwd_speed:.2f} / {teleop.bwd_speed:.2f} / {teleop.lat_speed:.2f} / {teleop.yaw_speed:.2f}]\n"
                f"[{local_lin_vel[0]:+.2f}, {local_lin_vel[1]:+.2f}, {local_ang_vel[2]:+.2f}]\n"
                f"{height_str}\n"
                f"{pitch_str}\n"
                "U/J/I: Height | Left/Right/T/G/Y: Pitch | Up: Reset All"
            )
            if show_overlay:
                mujoco.mjr_overlay(
                    mujoco.mjtFont.mjFONT_NORMAL,
                    mujoco.mjtGridPos.mjGRID_TOPLEFT,
                    viewport,
                    left_col,
                    right_col,
                    ctx,
                )

            if writer is not None and fb_w > 0 and fb_h > 0:
                rgb = np.empty((fb_h, fb_w, 3), dtype=np.uint8)
                depth = np.empty((fb_h, fb_w), dtype=np.float32)
                mujoco.mjr_readPixels(rgb, depth, viewport, ctx)
                writer.append_data(np.flipud(rgb))

            glfw.swap_buffers(window)

            remain = control_dt - (time.perf_counter() - tick_start)
            if remain > 0.0:
                time.sleep(remain)
    finally:
        if writer is not None:
            writer.close()
        ctx.free()
        glfw.destroy_window(window)
        glfw.terminate()

    return (
        policy_steps,
        cmd_hist,
        meas_hist,
        rpy_deg_hist,
        height_hist,
        target_height_hist,
        fall_count,
        teleop.emergency_stop,
    )


def main() -> int:
    """単一プロセス MuJoCo 上で学習済み Unitree G1 ポリシーを推論・評価・テレオペ操縦する．"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        choices=VALID_TASKS,
        default="walk",
        help="タスク種別（walk または walk_crouch，既定: walk）",
    )
    parser.add_argument(
        "--robot_model",
        choices=VALID_G1_MODELS,
        default="g1_23dof",
        help="評価・操縦する Unitree G1 モデル（g1_23dof または g1_29dof，既定: g1_23dof）",
    )
    parser.add_argument(
        "-c",
        "--checkpoint",
        type=str,
        default=None,
        help="モデルチェックポイントパス（既定: logs/checkpoints/model_latest_<robot_model>[_walk_crouch].pt）",
    )
    parser.add_argument(
        "--scene",
        type=str,
        default=None,
        help="MuJoCo シーン XML パス（既定: third_party/unitree_mujoco/unitree_robots/g1/scene_<23|29>dof.xml）",
    )
    parser.add_argument(
        "--robot_cfg",
        type=str,
        default=None,
        help="ロボット設定 YAML パス（既定: config/robot/unitree_<robot_model>.yaml）",
    )
    parser.add_argument("--env_cfg", type=str, default=None, help="環境設定 YAML パス")
    parser.add_argument("--train_cfg", type=str, default=None, help="学習設定 YAML パス")
    parser.add_argument("--command", nargs=3, type=float, default=[0.6, 0.0, 0.0], help="固定速度コマンド [vx, vy, wz]（既定: 0.6 0.0 0.0）")
    parser.add_argument("--height", type=float, default=None, help="目標ベース高さ [m]（walk_crouch 用．省略時は nominal_base_height）")
    parser.add_argument("--pitch", type=float, default=None, help="固定目標骨盤ピッチ角 [rad]（pitch_commands.enabled 時用）")
    parser.add_argument("--height_rate", type=float, default=0.15, help="テレオペ時の目標高さ変化速度 [m/s]（既定: 0.15）")
    parser.add_argument("--duration", type=float, default=None, help="実行時間 [s]（非 teleop 既定 10.0，teleop 既定 0.0=無制限）")
    parser.add_argument("--sim_dt", type=float, default=0.002, help="MuJoCo 物理刻み幅 [s]（既定: 0.002）")
    parser.add_argument("-v", "--viewer", action="store_true", help="MuJoCo ビューアを表示する")
    parser.add_argument("-r", "--record", type=str, default=None, help="MP4 録画保存先パス")
    parser.add_argument("--teleop", action="store_true", help="GLFW ウィンドウ上でキーボード押し続けリアルタイム操縦を有効化する")
    parser.add_argument("--_teleop_headless", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--device", type=str, default="cpu", help="推論デバイス（既定: cpu）")
    args = parser.parse_args()

    default_scene = (
        "third_party/unitree_mujoco/unitree_robots/g1/scene_29dof.xml"
        if args.robot_model == "g1_29dof"
        else "third_party/unitree_mujoco/unitree_robots/g1/scene_23dof.xml"
    )
    project_root = Path(os.environ.get("PIXI_PROJECT_ROOT", Path(__file__).resolve().parent.parent))
    if args.checkpoint:
        ckpt_path = _resolve_path(project_root, args.checkpoint)
    elif args.task == "walk_crouch":
        model_ckpt = _resolve_path(project_root, f"logs/checkpoints/model_latest_{args.robot_model}_walk_crouch.pt")
        fallback_ckpt = _resolve_path(project_root, "logs/checkpoints/model_latest_walk_crouch.pt")
        ckpt_path = model_ckpt if model_ckpt.exists() else fallback_ckpt
    else:
        model_ckpt = _resolve_path(project_root, f"logs/checkpoints/model_latest_{args.robot_model}.pt")
        fallback_ckpt = _resolve_path(project_root, "logs/checkpoints/model_latest.pt")
        ckpt_path = model_ckpt if model_ckpt.exists() else fallback_ckpt

    default_env = "config/env/g1_walk_crouch.yaml" if args.task == "walk_crouch" else "config/env/g1_walk.yaml"
    default_train = "config/train/g1_ppo_walk_crouch.yaml" if args.task == "walk_crouch" else "config/train/g1_ppo.yaml"
    scene_path = _resolve_path(project_root, args.scene or default_scene)
    robot_cfg_path = _resolve_path(project_root, args.robot_cfg or f"config/robot/unitree_{args.robot_model}.yaml")
    env_cfg_path = _resolve_path(project_root, args.env_cfg or default_env)
    train_cfg_path = _resolve_path(project_root, args.train_cfg or default_train)
    record_path = _resolve_path(project_root, args.record) if args.record else None

    for req_path, label in (
        (ckpt_path, "Checkpoint"),
        (scene_path, "MuJoCo scene XML"),
        (robot_cfg_path, "Robot config YAML"),
        (env_cfg_path, "Env config YAML"),
    ):
        if not req_path.exists():
            raise FileNotFoundError(f"{label} not found: {req_path}")

    train_cfg: dict[str, Any] = {}
    if train_cfg_path.exists():
        with train_cfg_path.open(encoding="utf-8") as stream:
            train_cfg = yaml.safe_load(stream) or {}

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    policy, obs_dim, act_dim = load_actor_policy(ckpt_path, train_cfg=train_cfg, device=device)

    controller = G1Sim2SimController(robot_cfg_path=robot_cfg_path, env_cfg_path=env_cfg_path)
    controller.configure_for_policy_dims(obs_dim, act_dim)
    if obs_dim != controller.num_obs or act_dim != controller.num_actions:
        raise ValueError(
            f"Checkpoint dims ({obs_dim} -> {act_dim}) mismatch G1Sim2SimController ({controller.num_obs} -> {controller.num_actions})."
        )
    want_height_cmd = bool(controller.env_cfg.get("height_commands", {}).get("enabled", False))
    want_pitch_cmd = bool(controller.env_cfg.get("pitch_commands", {}).get("enabled", False))
    if (want_height_cmd and not controller.enable_height_cmd) or (want_pitch_cmd and not controller.enable_pitch_cmd):
        print(
            f"CAUTION: Checkpoint {ckpt_path.name} (obs_dim={obs_dim}, act_dim={act_dim}) does not support "
            f"height_cmd={want_height_cmd}/pitch_cmd={want_pitch_cmd} from {env_cfg_path.name} "
            f"(resolved: height_cmd={controller.enable_height_cmd}, pitch_cmd={controller.enable_pitch_cmd}).",
            file=sys.stderr,
        )

    mj_model = mujoco.MjModel.from_xml_path(str(scene_path))
    mj_model.opt.timestep = float(args.sim_dt)
    mj_data = mujoco.MjData(mj_model)
    controller.bind_mujoco_model(mj_model)

    target_ctrl_dt = float(controller.env_cfg.get("sim_dt", 0.005)) * int(controller.env_cfg.get("decimation", 4))
    decimation = max(1, round(target_ctrl_dt / float(args.sim_dt)))
    control_dt = float(args.sim_dt) * decimation

    duration = float(args.duration) if args.duration is not None else (0.0 if args.teleop else 10.0)
    fixed_cmd = np.asarray(args.command, dtype=np.float64)
    init_cmd = np.zeros(3, dtype=np.float64) if args.teleop else fixed_cmd
    target_height = controller.nominal_base_height if args.height is None else float(args.height)
    if controller.enable_height_cmd and target_height < (controller.walk_min_height - 1e-4):
        fixed_cmd = np.zeros(3, dtype=np.float64)
        init_cmd = np.zeros(3, dtype=np.float64)
    if args.pitch is not None:
        target_pitch = float(np.clip(float(args.pitch), controller.pitch_range[0], controller.pitch_range[1]))
    elif controller.enable_pitch_cmd:
        target_pitch = float(
            np.clip(controller.compute_deep_min_pitch(target_height), controller.pitch_range[0], controller.pitch_range[1])
        )
    else:
        target_pitch = 0.0
    controller.reset_state(mj_model, mj_data, init_cmd, target_height=target_height, target_pitch=target_pitch)

    if args.teleop:
        steps, cmd_h, meas_h, rpy_h, h_h, tgt_h_h, falls, aborted = _run_teleop_glfw(
            robot_model=args.robot_model,
            mj_model=mj_model,
            mj_data=mj_data,
            controller=controller,
            policy=policy,
            device=device,
            sim_dt=float(args.sim_dt),
            decimation=decimation,
            duration=duration,
            record_path=record_path,
            initial_height=target_height,
            height_rate=float(args.height_rate),
            headless_test=bool(args._teleop_headless),
        )
        if record_path is not None and record_path.exists():
            print(f"Recorded video saved to: {record_path} ({record_path.stat().st_size / 1024.0:.1f} KB)")
        _print_summary(
            args.robot_model,
            steps,
            control_dt,
            cmd_h,
            meas_h,
            rpy_h,
            h_h,
            falls,
            teleop_aborted=aborted,
            sim_time=float(mj_data.time),
            target_height_hist=tgt_h_h if controller.enable_height_cmd else None,
        )
        return 0

    viewer = None
    if args.viewer:
        import mujoco.viewer as mj_viewer

        viewer = mj_viewer.launch_passive(mj_model, mj_data)

    renderer = None
    writer = None
    if record_path is not None:
        import imageio.v2 as imageio

        record_path.parent.mkdir(parents=True, exist_ok=True)
        req_w, req_h = 1280, 720
        mj_model.vis.global_.offwidth = max(int(mj_model.vis.global_.offwidth), req_w)
        mj_model.vis.global_.offheight = max(int(mj_model.vis.global_.offheight), req_h)
        renderer = mujoco.Renderer(
            mj_model,
            height=min(req_h, int(mj_model.vis.global_.offheight)),
            width=min(req_w, int(mj_model.vis.global_.offwidth)),
        )
        writer = imageio.get_writer(str(record_path), fps=round(1.0 / control_dt))

    cam = _init_pelvis_tracking_camera(mj_model, distance=2.4)

    max_steps = max(1, round(duration / control_dt))
    cmd_hist: list[np.ndarray] = []
    meas_hist: list[np.ndarray] = []
    rpy_deg_hist: list[np.ndarray] = []
    height_hist: list[float] = []
    target_height_hist: list[float] = []
    fall_count = 0
    term_cfg = controller.env_cfg.get("termination", {})
    default_z_thresh = 0.38 if controller.enable_height_cmd else 0.50
    min_safe_h = float(term_cfg.get("min_base_height", default_z_thresh))

    try:
        for _step_idx in range(max_steps):
            if viewer is not None and not viewer.is_running():
                break

            step_start = time.perf_counter()
            controller.infer_action(
                policy,
                device,
                fixed_cmd,
                control_dt,
                target_height=target_height,
                target_pitch=target_pitch,
            )
            for _ in range(decimation):
                controller.apply_pd_control(mj_data)
                mujoco.mj_step(mj_model, mj_data)

            controller.push_next_observation(
                mj_data,
                fixed_cmd,
                target_height=target_height,
                target_pitch=target_pitch,
            )
            base_pos, base_quat, local_lin_vel, local_ang_vel = controller.read_base_state(mj_data)
            rpy_deg = quat_to_rpy_np(base_quat) * (180.0 / math.pi)

            cmd_hist.append(fixed_cmd.copy())
            meas_hist.append(np.array([local_lin_vel[0], local_lin_vel[1], local_ang_vel[2]], dtype=np.float64))
            rpy_deg_hist.append(rpy_deg)
            height_hist.append(float(base_pos[2]))
            if controller.enable_height_cmd:
                target_height_hist.append(target_height)
            rel_pitch_deg = abs(float(rpy_deg[1]) - math.degrees(target_pitch))
            if (
                float(base_pos[2]) < min_safe_h
                or abs(float(rpy_deg[0])) > 40.0
                or rel_pitch_deg > 40.0
                or abs(float(rpy_deg[1])) > 70.0
            ):
                fall_count += 1

            if viewer is not None:
                viewer.sync()
            if renderer is not None and writer is not None:
                _update_tracking_camera(cam, base_pos, free_cam=True)
                renderer.update_scene(mj_data, camera=cam)
                writer.append_data(renderer.render())

            if viewer is not None:
                remain = control_dt - (time.perf_counter() - step_start)
                if remain > 0.0:
                    time.sleep(remain)
    finally:
        if writer is not None:
            writer.close()
        if renderer is not None:
            renderer.close()
        if viewer is not None:
            viewer.close()

    if record_path is not None and record_path.exists():
        print(f"Recorded video saved to: {record_path} ({record_path.stat().st_size / 1024.0:.1f} KB)")
    _print_summary(
        args.robot_model,
        len(cmd_hist),
        control_dt,
        cmd_hist,
        meas_hist,
        rpy_deg_hist,
        height_hist,
        fall_count,
        target_height_hist=target_height_hist if controller.enable_height_cmd else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
