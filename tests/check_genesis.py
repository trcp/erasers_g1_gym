#!/usr/bin/env python3
"""Genesis 上で Unitree R1 ヒューマノイドロボットを初期姿勢（qpos）でスポーンする検証スクリプト．"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

import genesis as gs
import torch
from gym_modules.env.terrain import TerrainGenerator
from gym_modules.robot import UnitreeR1, quat_to_rpy


def main() -> int:
    """Unitree R1 を初期姿勢（qpos）でスポーンし，PD 立位保持および任意の動画録画を行う．

    Returns
    -------
    int
        終了コード（正常終了時は 0）．
    """
    parser = argparse.ArgumentParser(description=__doc__)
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
        help="録画 MP4 ファイルの保存先パス（指定時は UnitreeR1.start_recording で録画する）",
    )
    args = parser.parse_args()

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
        spawn_xyz = tg.sample_spawn_positions(num_envs=2, z_offset=0.735, max_xy_offset=0.0)
        spawn_pos = tuple(float(v) for v in spawn_xyz[0])
    else:
        scene.add_entity(gs.morphs.Plane())

    # UnitreeR1 クラスを用いてロボットを Scene に追加（record 指定時は録画カメラを生成）
    robot = UnitreeR1(scene, spawn_pos=spawn_pos, record=bool(args.record))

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
        f"Check Genesis Final State: z={float(base_pos[2]):.4f} m, "
        f"RPY=[{float(base_rpy_deg[0]):+.2f}, {float(base_rpy_deg[1]):+.2f}, {float(base_rpy_deg[2]):+.2f}] deg, "
        f"max|q-q0|={max_q_err:.4f} rad"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
