#!/usr/bin/env python3
"""Unitree SDK2 Python（DDS）経由で MuJoCo 上の Unitree G1 を双方向制御・検証するテストクライアント．"""

from __future__ import annotations

import argparse
import math
import threading
import time
from typing import Any

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import (
    unitree_go_msg_dds__LowCmd_ as GoLowCmdDefault,
    unitree_hg_msg_dds__LowCmd_ as HGLowCmdDefault,
)
from unitree_sdk2py.idl.unitree_go.msg.dds_ import (
    LowCmd_ as GoLowCmd_,
    LowState_ as GoLowState_,
    SportModeState_,
)
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import (
    LowCmd_ as HGLowCmd_,
    LowState_ as HGLowState_,
)
from unitree_sdk2py.utils.crc import CRC

TOPIC_LOWCMD = "rt/lowcmd"
TOPIC_LOWSTATE = "rt/lowstate"
TOPIC_HIGHSTATE = "rt/sportmodestate"

VALID_G1_MODELS = ("g1_23dof", "g1_29dof")
G1_NUM_MOTORS = 29

# G1 23-DOF 時の DDS 29 スロット整列用ダミーインデックス（waist_roll/pitch + 左右 wrist_pitch/yaw）
G1_23DOF_DUMMY_SLOTS = frozenset({13, 14, 20, 21, 27, 28})
G1_ANKLE_SLOTS = frozenset({4, 5, 10, 11})
G1_KNEE_SLOTS = frozenset({3, 9})
G1_HEAVY_ARM_SLOTS = frozenset({15, 16, 22, 23})
G1_WRIST_ROT_SLOTS = frozenset({20, 21, 27, 28})


def _g1_pd_gains(index: int) -> tuple[float, float]:
    """G1 アクチュエータインデックスに応じた安定な (kp, kd) を返す（unitree_g1 YAML 準拠）．"""
    if index in G1_KNEE_SLOTS:
        return 150.0, 4.0
    if index in G1_ANKLE_SLOTS:
        return 40.0, 2.0
    if index < 15:  # hip / waist
        return 100.0, 2.0
    if index in G1_HEAVY_ARM_SLOTS:
        return 40.0, 1.0
    if index in G1_WRIST_ROT_SLOTS:
        return 10.0, 0.5
    return 20.0, 1.0  # shoulder_yaw / elbow / wrist_roll


# G1 既定立位関節角（index 0..28）
G1_DEFAULT_Q: dict[int, float] = {
    0: -0.1,   # left_hip_pitch
    3: 0.3,    # left_knee
    4: -0.2,   # left_ankle_pitch
    6: -0.1,   # right_hip_pitch
    9: 0.3,    # right_knee
    10: -0.2,  # right_ankle_pitch
    15: 0.35,  # left_shoulder_pitch
    16: 0.18,  # left_shoulder_roll
    18: 0.87,  # left_elbow
    22: 0.35,  # right_shoulder_pitch
    23: -0.18, # right_shoulder_roll
    25: 0.87,  # right_elbow
}


def main() -> int:
    """``rt/lowstate``・``rt/sportmodestate`` を受信しながら ``CRC()`` 付き ``rt/lowcmd`` を送信し応答を検証する．"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", type=str, default="g1", help="ロボット名（g1, r1, go2 等，既定値 g1）")
    parser.add_argument(
        "--robot_model",
        choices=VALID_G1_MODELS,
        default="g1_23dof",
        help="Unitree G1 モデル種別（g1_23dof または g1_29dof，既定値 g1_23dof）",
    )
    parser.add_argument("--domain_id", type=int, default=1, help="CycloneDDS ドメイン ID（既定値 1）")
    parser.add_argument("--interface", type=str, default="lo", help="CycloneDDS インタフェース（既定値 lo）")
    parser.add_argument("--duration", type=float, default=8.0, help="制御コマンド送信継続時間 [s]（既定値 8.0）")
    parser.add_argument("--rate_hz", type=float, default=200.0, help="LowCmd 送信周波数 [Hz]（既定値 200.0）")
    args = parser.parse_args()

    use_hg = args.robot in {"r1", "g1", "h1_2", "h2"}
    dummy_slots = G1_23DOF_DUMMY_SLOTS if (args.robot == "g1" and args.robot_model == "g1_23dof") else frozenset()

    lock = threading.Lock()
    state_count = 0
    high_count = 0
    latest_q: list[float] = []
    latest_dq: list[float] = []
    latest_tau: list[float] = []
    latest_pos: list[float] = [0.0, 0.0, 0.0]

    def on_low_state(msg: Any) -> None:
        nonlocal state_count, latest_q, latest_dq, latest_tau
        n = G1_NUM_MOTORS if use_hg else 12
        with lock:
            state_count += 1
            latest_q = [float(msg.motor_state[i].q) for i in range(n)]
            latest_dq = [float(msg.motor_state[i].dq) for i in range(n)]
            latest_tau = [float(msg.motor_state[i].tau_est) for i in range(n)]

    def on_high_state(msg: SportModeState_) -> None:
        nonlocal high_count, latest_pos
        with lock:
            high_count += 1
            latest_pos = [float(msg.position[k]) for k in range(3)]

    ChannelFactoryInitialize(int(args.domain_id), str(args.interface))
    low_state_cls = HGLowState_ if use_hg else GoLowState_
    low_cmd_cls = HGLowCmd_ if use_hg else GoLowCmd_

    low_state_sub = ChannelSubscriber(TOPIC_LOWSTATE, low_state_cls)
    high_state_sub = ChannelSubscriber(TOPIC_HIGHSTATE, SportModeState_)
    low_cmd_pub = ChannelPublisher(TOPIC_LOWCMD, low_cmd_cls)

    low_state_sub.Init(on_low_state, 10)
    high_state_sub.Init(on_high_state, 10)
    low_cmd_pub.Init()
    crc = CRC()

    try:
        wait_start = time.perf_counter()
        while time.perf_counter() - wait_start < 5.0:
            with lock:
                if state_count > 0:
                    break
            time.sleep(0.02)

        with lock:
            init_count = state_count
            init_q = list(latest_q)
        if init_count == 0:
            raise RuntimeError("Timed out waiting for rt/lowstate from MuJoCo simulator.")

        print(
            f"DDS handshake OK [{args.robot}/{args.robot_model}]: rx_lowstate={init_count}, "
            f"base_pos={latest_pos}, q[15(L_sh_p)]={init_q[15]:+.4f}"
        )

        cmd = HGLowCmdDefault() if use_hg else GoLowCmdDefault()
        if not use_hg:
            cmd.head[0] = 0xFE
            cmd.head[1] = 0xEF
            cmd.level_flag = 0xFF
            cmd.gpio = 0

        dt = 1.0 / max(10.0, args.rate_hz)
        start_t = time.perf_counter()
        sent_count = 0
        max_abs_arm_move = 0.0
        final_arm_err = 0.0

        while True:
            t_elapsed = time.perf_counter() - start_t
            if t_elapsed >= args.duration:
                break

            if args.robot == "g1":
                arm_wave = 0.45 * math.sin(2.0 * math.pi * 0.5 * t_elapsed)
                target_l_sh_p = 0.35 + arm_wave
                target_r_sh_p = 0.35 - arm_wave
                for i in range(G1_NUM_MOTORS):
                    mc = cmd.motor_cmd[i]
                    if i in dummy_slots:
                        mc.mode = 0
                        mc.q = 0.0
                        mc.dq = 0.0
                        mc.tau = 0.0
                        mc.kp = 0.0
                        mc.kd = 0.0
                    else:
                        mc.mode = 1
                        mc.dq = 0.0
                        mc.tau = 0.0
                        mc.q = G1_DEFAULT_Q.get(i, 0.0)
                        if i == 15:
                            mc.q = target_l_sh_p
                        elif i == 22:
                            mc.q = target_r_sh_p
                        mc.kp, mc.kd = _g1_pd_gains(i)
            else:
                for i in range(12):
                    cmd.motor_cmd[i].mode = 1
                    cmd.motor_cmd[i].q = 0.0
                    cmd.motor_cmd[i].dq = 0.0
                    cmd.motor_cmd[i].kp = 20.0
                    cmd.motor_cmd[i].kd = 0.5
                    cmd.motor_cmd[i].tau = 0.0

            cmd.crc = crc.Crc(cmd)
            low_cmd_pub.Write(cmd)
            sent_count += 1

            with lock:
                if args.robot == "g1" and len(latest_q) >= G1_NUM_MOTORS:
                    max_abs_arm_move = max(max_abs_arm_move, abs(latest_q[15] - init_q[15]))
                    final_arm_err = abs((0.35 + 0.45 * math.sin(2.0 * math.pi * 0.5 * t_elapsed)) - latest_q[15])

            time.sleep(dt)

        with lock:
            rx_low = state_count
            rx_high = high_count
            end_pos = list(latest_pos)
            end_q15 = latest_q[15] if len(latest_q) > 15 else 0.0
            end_tau15 = latest_tau[15] if len(latest_tau) > 15 else 0.0
            end_ank_dq = max(abs(latest_dq[i]) for i in G1_ANKLE_SLOTS) if len(latest_dq) > 11 else 0.0

        print(
            f"DDS Control Summary [{args.robot}/{args.robot_model}]: sent_lowcmd={sent_count}, rx_lowstate={rx_low}, "
            f"rx_sportmodestate={rx_high}, base_pos=[{end_pos[0]:+.3f}, {end_pos[1]:+.3f}, {end_pos[2]:+.3f}], "
            f"L_sh_p_q={end_q15:+.4f} rad, max_arm_delta={max_abs_arm_move:.4f} rad, "
            f"final_err={final_arm_err:.4f} rad, tau_est={end_tau15:+.3f} Nm, end_ank_max_dq={end_ank_dq:.4f} rad/s"
        )
        if rx_low <= init_count:
            raise RuntimeError("LowState counter did not advance during control loop.")
        if args.robot == "g1" and max_abs_arm_move < 0.15:
            raise RuntimeError(f"Expected G1 left_shoulder_pitch motion >= 0.15 rad, got {max_abs_arm_move:.4f} rad.")
    finally:
        for ch in (low_state_sub, high_state_sub, low_cmd_pub):
            try:
                ch.Close()
            except Exception:
                pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
