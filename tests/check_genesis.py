#!/usr/bin/env python3
"""Genesis 上で Unitree G1 ヒューマノイドロボットを初期姿勢（qpos）でスポーンする検証スクリプト．"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

import genesis as gs
import torch
import yaml
from gym_modules.env.terrain import TerrainGenerator
from gym_modules.robot import UnitreeG1, quat_to_rpy

VALID_ROBOT_MODELS = ("g1_23dof", "g1_29dof")


def _load_spawn_z(robot_cfg_path: str) -> float:
    """ロボット設定 YAML から spawn_pos[2] を読み出す（既定値 0.793 m）．"""
    cfg_file = Path(robot_cfg_path)
    if not cfg_file.is_absolute():
        cfg_file = Path(os.environ.get("PIXI_PROJECT_ROOT", ".")) / cfg_file
    with cfg_file.open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream) or {}
    spawn = data.get("spawn_pos", [0.0, 0.0, 0.793])
    return float(spawn[2])


def main() -> int:
    """Unitree G1 を初期姿勢（qpos）でスポーンし，PD 立位保持および任意の動画録画を行う．

    Returns
    -------
    int
        終了コード（正常終了時は 0）．
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robot_model",
        choices=VALID_ROBOT_MODELS,
        default="g1_23dof",
        help="検証する Unitree G1 モデル（g1_23dof または g1_29dof，既定値は g1_23dof）",
    )
    parser.add_argument("--robot_cfg", type=str, default=None, help="ロボット設定 YAML パス（省略時は --robot_model に対応）")
    parser.add_argument("-v", "--viewer", action="store_true", help="Genesis ビューアを表示する")
    parser.add_argument(
        "-t",
        "--terrain",
        type=str,
        default=None,
        help="地形検証用 YAML コンフィグのパス（省略時は基底 Plane のみ）",
    )
    parser.add_argument(
        "-r",
        "--record",
        type=str,
        default=None,
        help="録画 MP4 ファイルの保存先パス（指定時は UnitreeG1.start_recording で録画する）",
    )
    args = parser.parse_args()

    robot_cfg_path = args.robot_cfg or f"config/robot/unitree_{args.robot_model}.yaml"

    gs.init(logging_level="warning")
    scene = gs.Scene(show_viewer=args.viewer)

    # 地形設定が指定されている場合は TerrainGenerator で地形を生成
    spawn_pos: tuple[float, float, float] | None = None
    if args.terrain:
        terrain_path = args.terrain
        if not os.path.isabs(terrain_path):
            terrain_path = os.path.join(os.environ.get("PIXI_PROJECT_ROOT", "."), terrain_path)
        tg = TerrainGenerator(scene)
        tg.load_config(terrain_path)
        scene = tg.generate()
        z_offset = _load_spawn_z(robot_cfg_path)
        spawn_xyz = tg.sample_spawn_positions(num_envs=2, z_offset=z_offset, max_xy_offset=0.0)
        spawn_pos = tuple(float(v) for v in spawn_xyz[0])
    else:
        scene.add_entity(gs.morphs.Plane())

    # UnitreeG1 クラスを用いてロボットを Scene に追加（record 指定時は録画カメラを生成）
    robot = UnitreeG1(scene, config=robot_cfg_path, spawn_pos=spawn_pos, record=bool(args.record))

    # Scene のビルド
    scene.build()

    # 関節マッピングおよび PD ゲイン設定
    robot.setup_dofs()

    # ノミナル初期立位姿勢（qpos）をロボットに適用
    robot.set_default_posture()

    out_video_path: Path | None = None
    if args.record:
        raw_path = Path(args.record)
        out_video_path = (
            raw_path if raw_path.is_absolute() else Path(os.environ.get("PIXI_PROJECT_ROOT", ".")) / raw_path
        )
        robot.start_recording(out_video_path, fps=50)

    # シミュレーション実行（既定 dt=0.01s で 10.0 秒 = 1000 ステップ，PD 位置保持・50fps 録画）
    num_steps = 1000
    try:
        if args.record:
            for step_idx in range(num_steps):
                robot.control_dofs_position(robot.default_dof_pos)
                scene.step()
                if step_idx % 2 == 0:
                    robot.render_camera()
        else:
            start_time = time.time()
            while time.time() - start_time < 10.0:
                robot.control_dofs_position(robot.default_dof_pos)
                scene.step()
    finally:
        if args.record and out_video_path is not None:
            robot.stop_recording()
            size_kb = out_video_path.stat().st_size / 1024.0 if out_video_path.exists() else 0.0
            print(f"Recorded video saved to: {out_video_path} ({size_kb:.1f} KB)")

    base_pos = robot.get_base_pos().detach().reshape(-1)
    base_quat = robot.get_base_quat().detach().reshape(1, 4)
    base_rpy_deg = quat_to_rpy(base_quat).reshape(-1) * (180.0 / 3.141592653589793)
    dof_pos = robot.get_dof_pos().detach().reshape(-1)
    max_q_err = float(torch.max(torch.abs(dof_pos - robot.default_dof_pos)).item())
    print(
        f"Check Genesis [{args.robot_model}] Final State: z={float(base_pos[2]):.4f} m, "
        f"RPY=[{float(base_rpy_deg[0]):+.2f}, {float(base_rpy_deg[1]):+.2f}, {float(base_rpy_deg[2]):+.2f}] deg, "
        f"max|q-q0|={max_q_err:.4f} rad"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
