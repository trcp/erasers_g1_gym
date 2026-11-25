#!/usr/bin/env python3
"""Unitree SDK2 Python（DDS）連携対応 MuJoCo シミュレータ起動エントリポイント．"""

from __future__ import annotations

import argparse
import os
import sys

if not ("-v" in sys.argv or "--viewer" in sys.argv):
    os.environ.setdefault("MUJOCO_GL", "egl")

from gym_modules.mujoco_bridge import UnitreeMujocoBridge

VALID_G1_MODELS = ("g1_23dof", "g1_29dof")


def _resolve_scene(robot: str, robot_model: str, raw_scene: str | None) -> str:
    if raw_scene:
        return raw_scene
    if robot == "g1":
        return "scene_29dof.xml" if robot_model == "g1_29dof" else "scene_23dof.xml"
    return "scene.xml"


def main() -> int:
    """MuJoCo-DDS ブリッジを起動し，設定された期間またはビューア終了まで物理ステップを実行する．"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", type=str, default="g1", help="ロボット名（例: g1, r1, go2，既定値 g1）")
    parser.add_argument(
        "--robot_model",
        choices=VALID_G1_MODELS,
        default="g1_23dof",
        help="Unitree G1 モデル種別（g1_23dof または g1_29dof，既定値 g1_23dof）",
    )
    parser.add_argument("--scene", type=str, default=None, help="シーン XML ファイル名（未指定時はモデル種別から自動選択）")
    parser.add_argument("--domain_id", type=int, default=1, help="CycloneDDS ドメイン ID（既定値 1）")
    parser.add_argument("--interface", type=str, default="lo", help="CycloneDDS ネットワークインタフェース（既定値 lo）")
    parser.add_argument("--sim_dt", type=float, default=0.002, help="物理ステップ刻み幅 [s]（既定値 0.002）")
    parser.add_argument("--duration", type=float, default=0.0, help="自動終了までの物理時間 [s]（0 以下で無制限）")
    parser.add_argument("-v", "--viewer", action="store_true", help="MuJoCo ビューアを表示する")
    parser.add_argument("-r", "--record", type=str, default=None, help="オフスクリーン録画 MP4 ファイルパス")
    parser.add_argument("--elastic_band", action="store_true", help="仮想吊り下げバネ支持を有効化する")
    parser.add_argument("--print_info", action="store_true", help="MJCF のリンク・アクチュエータ情報を出力する")
    parser.add_argument("--use_joystick", action="store_true", help="ゲームパッド入力転送を有効化する")
    args = parser.parse_args()

    scene_file = _resolve_scene(args.robot, args.robot_model, args.scene)
    bridge = UnitreeMujocoBridge(
        robot=args.robot,
        scene=scene_file,
        domain_id=args.domain_id,
        interface=args.interface,
        sim_dt=args.sim_dt,
        use_joystick=args.use_joystick,
    )
    try:
        if args.print_info:
            bridge.print_scene_information()
        bridge.run(
            duration=args.duration,
            show_viewer=args.viewer,
            record_path=args.record,
            elastic_band=args.elastic_band,
        )
    finally:
        bridge.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
