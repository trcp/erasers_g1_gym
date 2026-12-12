#!/usr/bin/env python3
"""Unitree G1（23-DOF / 29-DOF）実機向け Sim2Real デプロイ（Unitree SDK2 Python / CycloneDDS）タスク．"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import gc
import math
import os
from pathlib import Path
import signal
import struct
import sys
import time
from typing import Any
import xml.etree.ElementTree as ET

# PyTorch/BLAS の OpenMP 多スレッドバリア競合による推論スパイクを防止するため import 前に既定 1 スレッド固定
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from cyclonedds.core import Policy, Qos
from cyclonedds.internal import InvalidSample
from cyclonedds.sub import DataReader
from cyclonedds.topic import Topic
import numpy as np
import torch
import yaml

from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
from unitree_sdk2py.core.channel import ChannelFactory, ChannelFactoryInitialize, ChannelPublisher
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_ as HGLowCmdDefault
from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import (
    IMUState_ as HGIMUState_,
    LowCmd_ as HGLowCmd_,
    LowState_ as HGLowState_,
)
from unitree_sdk2py.utils.crc import CRC

from gym_modules.sim2sim_policy import (
    _resolve_joint_param_array,
    compute_g1_deep_min_pitch,
    compute_g1_gait_clock,
    compute_g1_kneel_ref_dof_pos_np,
    get_gravity_orientation_np,
    load_actor_policy,
    quat_rotate_inverse_np,
    quat_to_rpy_np,
    step_kneel_ref_slew,
    update_g1_kneel_latch,
)

TOPIC_LOWCMD = "rt/lowcmd"
TOPIC_LOWSTATE = "rt/lowstate"
TOPIC_SPORTMODE = "rt/sportmodestate"
TOPIC_ODOMMODE = "rt/lf/odommodestate"
TOPIC_SECONDARY_IMU = "rt/secondary_imu"
TOPIC_ARM_SDK = "rt/arm_sdk"

LIN_VEL_CODE_ZERO = 0
LIN_VEL_CODE_SPORTMODE = 1
LIN_VEL_CODE_ODOM = 2

VALID_G1_MODELS = ("g1_23dof", "g1_29dof")
VALID_TASKS = ("walk", "walk_crouch")
G1_NUM_MOTORS = 29
G1_ARM_SDK_WEIGHT_SLOT = 29
MODE_PR = 0  # Series Pitch/Roll joint coordinates

# Unitree G1 公式 29 モータスロット対応（unitree_sdk2_python G1JointIndex 準拠）
G1_CANONICAL_JOINT_SLOTS: dict[str, int] = {
    "left_hip_pitch_joint": 0,
    "left_hip_roll_joint": 1,
    "left_hip_yaw_joint": 2,
    "left_knee_joint": 3,
    "left_ankle_pitch_joint": 4,
    "left_ankle_roll_joint": 5,
    "right_hip_pitch_joint": 6,
    "right_hip_roll_joint": 7,
    "right_hip_yaw_joint": 8,
    "right_knee_joint": 9,
    "right_ankle_pitch_joint": 10,
    "right_ankle_roll_joint": 11,
    "waist_yaw_joint": 12,
    "waist_roll_joint": 13,
    "waist_pitch_joint": 14,
    "left_shoulder_pitch_joint": 15,
    "left_shoulder_roll_joint": 16,
    "left_shoulder_yaw_joint": 17,
    "left_elbow_joint": 18,
    "left_wrist_roll_joint": 19,
    "left_wrist_pitch_joint": 20,
    "left_wrist_yaw_joint": 21,
    "right_shoulder_pitch_joint": 22,
    "right_shoulder_roll_joint": 23,
    "right_shoulder_yaw_joint": 24,
    "right_elbow_joint": 25,
    "right_wrist_roll_joint": 26,
    "right_wrist_pitch_joint": 27,
    "right_wrist_yaw_joint": 28,
}


class DeployState(Enum):
    """実機安全ステートマシンの状態遷移．"""

    ZERO_TORQUE = 0
    DEFAULT_POS = 1
    RUNNING_POLICY = 2
    DAMPING_STOP = 3


@dataclass
class RemoteState:
    """Unitree 40 バイト ``wireless_remote`` のデコード済み状態．"""

    lx: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    ly: float = 0.0
    r1: bool = False
    l1: bool = False
    start: bool = False
    select: bool = False
    r2: bool = False
    l2: bool = False
    f1: bool = False
    f3: bool = False
    a: bool = False
    b: bool = False
    x: bool = False
    y: bool = False
    up: bool = False
    right: bool = False
    down: bool = False
    left: bool = False


class WirelessRemoteParser:
    """``LowState_.wireless_remote``（40 バイト）を解析し安全速度指令へ変換する．"""

    def __init__(self, stick_deadzone: float = 0.08) -> None:
        self.stick_deadzone = float(stick_deadzone)
        self._prev_buttons: dict[str, bool] = {}

    @staticmethod
    def _clamp_stick(val: float, deadzone: float) -> float:
        val = max(-1.0, min(1.0, float(val)))
        return 0.0 if abs(val) < deadzone else val

    def parse(self, raw_bytes: Any) -> RemoteState:
        """40 バイト配列からスティック・ボタン状態を復元する．"""
        buf = bytes(int(b) & 0xFF for b in raw_bytes)
        if len(buf) < 24:
            return RemoteState()

        lx, rx, ry, _, ly = struct.unpack("<5f", buf[4:24])
        d1, d2 = buf[2], buf[3]
        dz = self.stick_deadzone
        return RemoteState(
            lx=self._clamp_stick(lx, dz),
            rx=self._clamp_stick(rx, dz),
            ry=self._clamp_stick(ry, dz),
            ly=self._clamp_stick(ly, dz),
            r1=bool((d1 >> 0) & 1),
            l1=bool((d1 >> 1) & 1),
            start=bool((d1 >> 2) & 1),
            select=bool((d1 >> 3) & 1),
            r2=bool((d1 >> 4) & 1),
            l2=bool((d1 >> 5) & 1),
            f1=bool((d1 >> 6) & 1),
            f3=bool((d1 >> 7) & 1),
            a=bool((d2 >> 0) & 1),
            b=bool((d2 >> 1) & 1),
            x=bool((d2 >> 2) & 1),
            y=bool((d2 >> 3) & 1),
            up=bool((d2 >> 4) & 1),
            right=bool((d2 >> 5) & 1),
            down=bool((d2 >> 6) & 1),
            left=bool((d2 >> 7) & 1),
        )

    def rising_edge(self, remote: RemoteState, button_name: str) -> bool:
        """対象ボタンの立ち上がりエッジ（False -> True）を検出する．"""
        curr = bool(getattr(remote, button_name, False))
        prev = self._prev_buttons.get(button_name, False)
        self._prev_buttons[button_name] = curr
        return curr and not prev

    @staticmethod
    def is_emergency_stop(remote: RemoteState) -> bool:
        """非常停止トリガ（Select / L1+R1 同時押し）を判定する．"""
        return bool(remote.select or (remote.l1 and remote.r1))

    @staticmethod
    def resolve_velocity_limits(
        env_cfg: dict[str, Any],
        max_cmd: tuple[float, float, float] | None,
    ) -> tuple[np.ndarray, float]:
        """環境設定または明示引数から前進・左右・旋回上限 [vx, vy, wz] と後退上限幅を解決する．"""
        cmd_cfg = env_cfg.get("commands", {})
        vx_range = cmd_cfg.get("lin_vel_x", [-0.6, 1.5])
        vy_range = cmd_cfg.get("lin_vel_y", [-0.5, 0.5])
        wz_range = cmd_cfg.get("ang_vel_yaw", [-1.57, 1.57])
        if max_cmd is not None:
            resolved = np.array(
                [abs(float(max_cmd[0])), abs(float(max_cmd[1])), abs(float(max_cmd[2]))],
                dtype=np.float64,
            )
            return resolved, float(resolved[0])
        vx_fwd = min(1.5, abs(float(vx_range[1])))
        vy_max = max(abs(float(vy_range[0])), abs(float(vy_range[1])))
        wz_max = max(abs(float(wz_range[0])), abs(float(wz_range[1])))
        resolved = np.array([vx_fwd, vy_max, wz_max], dtype=np.float64)
        min_vx = min(vx_fwd, abs(float(vx_range[0])))
        return resolved, float(min_vx)

    @staticmethod
    def to_velocity_command(
        remote: RemoteState,
        max_cmd: np.ndarray,
        min_vx: float | None = None,
    ) -> np.ndarray:
        """左右スティック入力をボディ基準速度コマンド [vx, vy, wz] へ変換する．

        - 左スティック上下 (``ly``) -> 前進・後退 (``vx``)
        - 左スティック左右 (``lx``) -> 左右移動 (``vy = -lx * max_vy``)
        - 右スティック左右 (``rx``) -> 旋回 (``wz = -rx * max_wz``)
        """
        ly = float(remote.ly)
        max_vx = float(max_cmd[0])
        back_scale = max_vx if min_vx is None else min(max_vx, abs(float(min_vx)))
        vx = ly * (max_vx if ly >= 0.0 else back_scale)
        vy = -float(remote.lx) * float(max_cmd[1])
        wz = -float(remote.rx) * float(max_cmd[2])
        return np.array([vx, vy, wz], dtype=np.float64)

    @staticmethod
    def step_height_command(
        remote: RemoteState,
        height_goal: float,
        height_cmd: float,
        *,
        up_pressed: bool,
        nominal_height: float,
        min_height: float,
        max_height: float,
        height_rate: float,
        dt: float,
    ) -> tuple[float, float]:
        """右スティック上下 (``ry``) と ``Up`` ボタンから目標高さをレート制限付きで滑らかに更新する．"""
        if up_pressed:
            new_goal = float(nominal_height)
        else:
            new_goal = float(height_goal) + float(remote.ry) * float(height_rate) * float(dt)
        new_goal = min(float(max_height), max(float(min_height), new_goal))

        max_delta = max(0.0, float(height_rate) * float(dt))
        diff = new_goal - float(height_cmd)
        if abs(diff) <= max_delta:
            new_cmd = new_goal
        else:
            new_cmd = float(height_cmd) + (max_delta if diff > 0.0 else -max_delta)
        return new_goal, new_cmd

    @staticmethod
    def step_pitch_command(
        remote: RemoteState,
        pitch_goal: float,
        pitch_cmd: float,
        *,
        up_pressed: bool,
        min_req_pitch: float,
        min_pitch: float,
        max_pitch: float,
        pitch_rate: float,
        dt: float,
    ) -> tuple[float, float]:
        """十字キー左右 (``left``/``right``) と ``Up`` ボタンから目標骨盤ピッチをレート制限付きで滑らかに更新する．"""
        if up_pressed:
            new_goal = 0.0
        elif remote.right and not remote.left:
            new_goal = float(pitch_goal) + float(pitch_rate) * float(dt)
        elif remote.left and not remote.right:
            new_goal = float(pitch_goal) - float(pitch_rate) * float(dt)
        else:
            new_goal = float(pitch_goal)
        new_goal = min(float(max_pitch), max(float(min_pitch), new_goal))

        eff_goal = min(float(max_pitch), max(float(min_pitch), max(new_goal, float(min_req_pitch))))
        max_delta = max(0.0, float(pitch_rate) * float(dt))
        diff = eff_goal - float(pitch_cmd)
        if abs(diff) <= max_delta:
            new_cmd = eff_goal
        else:
            new_cmd = float(pitch_cmd) + (max_delta if diff > 0.0 else -max_delta)
        return new_goal, min(float(max_pitch), max(float(min_pitch), new_cmd))


def _resolve_path(project_root: Path, raw_path: str) -> Path:
    path = Path(raw_path).expanduser()
    return path if path.is_absolute() else (project_root / path)


def _load_joint_limits_from_mjcf(mjcf_path: Path, joint_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """MuJoCo に依存せず MJCF XML から安全用関節可動域（lower, upper）を抽出する．"""
    lower = np.full(len(joint_names), -math.pi, dtype=np.float64)
    upper = np.full(len(joint_names), math.pi, dtype=np.float64)
    if not mjcf_path.exists():
        return lower, upper

    ranges: dict[str, tuple[float, float]] = {}
    root = ET.parse(mjcf_path).getroot()
    for elem in root.iter("joint"):
        jname = elem.attrib.get("name")
        jrange = elem.attrib.get("range")
        if jname and jrange:
            parts = jrange.split()
            if len(parts) == 2:
                ranges[jname] = (float(parts[0]), float(parts[1]))

    for idx, jname in enumerate(joint_names):
        if jname in ranges:
            lower[idx], upper[idx] = ranges[jname]
    return lower, upper


class TelemetryRecorder:
    """実機デプロイ中の 50 Hz センサ・推論・指令テレメトリを記録し `.npz` へ保存する．"""

    def __init__(
        self,
        robot_model: str,
        joint_names: list[str],
        kp: np.ndarray,
        kd: np.ndarray,
        default_dof_pos: np.ndarray,
        include_actor_lin_vel: bool = False,
        policy_action_indices: np.ndarray | None = None,
        enable_height_cmd: bool = False,
        enable_pitch_cmd: bool = False,
    ) -> None:
        self.meta: dict[str, Any] = {
            "robot_model": np.array([robot_model]),
            "joint_names": np.array(joint_names),
            "kp": np.asarray(kp, dtype=np.float64),
            "kd": np.asarray(kd, dtype=np.float64),
            "default_dof_pos": np.asarray(default_dof_pos, dtype=np.float64),
            "include_actor_lin_vel": np.array([bool(include_actor_lin_vel)], dtype=bool),
            "enable_height_cmd": np.array([bool(enable_height_cmd)], dtype=bool),
            "enable_pitch_cmd": np.array([bool(enable_pitch_cmd)], dtype=bool),
            "policy_action_indices": np.asarray(
                policy_action_indices if policy_action_indices is not None else np.arange(len(joint_names)),
                dtype=np.int32,
            ),
        }
        self._cols: dict[str, list[Any]] = {
            "wall_time": [],
            "loop_dt": [],
            "infer_dt": [],
            "lowstate_tick": [],
            "lowstate_age_s": [],
            "sport_age_s": [],
            "odom_age_s": [],
            "secondary_imu_age_s": [],
            "lin_vel_source_used": [],
            "deploy_state": [],
            "imu_quat": [],
            "imu_rpy": [],
            "imu_gyro": [],
            "imu_acc": [],
            "secondary_imu_quat": [],
            "secondary_imu_gyro": [],
            "projected_gravity": [],
            "local_lin_vel": [],
            "sport_vel_world": [],
            "odom_vel_world": [],
            "cmd_vel": [],
            "cmd_height": [],
            "cmd_pitch": [],
            "dof_pos": [],
            "dof_vel": [],
            "dof_tau_est": [],
            "target_dof_pos": [],
            "raw_actions": [],
        }

    def __len__(self) -> int:
        return len(self._cols["wall_time"])

    def record(self, **sample: Any) -> None:
        for key, buf in self._cols.items():
            if key == "cmd_pitch":
                buf.append(sample.get("cmd_pitch", 0.0))
            else:
                buf.append(sample[key])

    def save(self, out_dir: Path) -> Path | None:
        if len(self) == 0:
            return None
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "telemetry.npz"
        payload = dict(self.meta)
        for key, vals in self._cols.items():
            dtype = np.int64 if key == "lowstate_tick" else (
                np.int32 if key in ("lin_vel_source_used", "deploy_state") else np.float64
            )
            payload[key] = np.asarray(vals, dtype=dtype)
        np.savez_compressed(out_path, **payload)
        return out_path


def _dominant_freq_hz(signal_arr: np.ndarray, dt: float) -> tuple[float, float]:
    """時系列信号の平均除去後 FFT 主周波数 [Hz] と振幅 (peak-to-peak) を返す．"""
    if len(signal_arr) < 8 or dt <= 0.0:
        return 0.0, 0.0
    centered = signal_arr - np.mean(signal_arr)
    spec = np.abs(np.fft.rfft(centered))
    freqs = np.fft.rfftfreq(len(centered), d=dt)
    if len(spec) <= 1:
        return 0.0, float(np.max(signal_arr) - np.min(signal_arr))
    spec[0] = 0.0
    peak_idx = int(np.argmax(spec))
    return float(freqs[peak_idx]), float(np.max(signal_arr) - np.min(signal_arr))


def analyze_telemetry_log(log_path: Path) -> int:
    """保存済み ``telemetry.npz`` を読み込み実機デプロイ診断サマリを標準出力へ表示する．"""
    if not log_path.exists():
        raise FileNotFoundError(f"Telemetry log not found: {log_path}")

    with np.load(log_path, allow_pickle=False) as data:
        robot_model = str(data["robot_model"][0])
        include_actor_lin_vel = bool(data["include_actor_lin_vel"][0]) if "include_actor_lin_vel" in data.files else True
        joint_names = [str(x) for x in data["joint_names"]]
        default_q = data["default_dof_pos"]
        wall_time = data["wall_time"]
        loop_dt = data["loop_dt"]
        infer_dt = data["infer_dt"]
        tick = data["lowstate_tick"]
        low_age = data["lowstate_age_s"]
        sport_age = data["sport_age_s"]
        odom_age = data["odom_age_s"]
        sec_age = data["secondary_imu_age_s"]
        lv_src = data["lin_vel_source_used"]
        states = data["deploy_state"]
        imu_quat = data["imu_quat"]
        imu_gyro = data["imu_gyro"]
        sec_quat = data["secondary_imu_quat"]
        dof_pos = data["dof_pos"]
        dof_vel = data["dof_vel"]
        dof_tau = data["dof_tau_est"]
        kp_arr = data["kp"]
        kd_arr = data["kd"]
        target_q = data["target_dof_pos"]
        raw_act = data["raw_actions"]
        cmd_height = data["cmd_height"] if "cmd_height" in data.files else None
        enable_height_cmd = bool(data["enable_height_cmd"][0]) if "enable_height_cmd" in data.files else False
        act_indices = (
            [int(x) for x in data["policy_action_indices"]]
            if "policy_action_indices" in data.files
            else list(range(raw_act.shape[1]))
        )
        act_col_map = {dof_idx: col_idx for col_idx, dof_idx in enumerate(act_indices)}

    n_samples = len(wall_time)
    if n_samples == 0:
        print(f"Telemetry log is empty: {log_path}")
        return 0

    def_mask = states == DeployState.DEFAULT_POS.value
    pol_mask = states == DeployState.RUNNING_POLICY.value
    valid_dt = loop_dt[loop_dt > 0.0]
    mean_dt = float(np.mean(valid_dt)) if len(valid_dt) > 0 else 0.02

    rpy_deg = np.stack([quat_to_rpy_np(q) * (180.0 / math.pi) for q in imu_quat], axis=0)
    sec_rpy_deg = np.stack([quat_to_rpy_np(q) * (180.0 / math.pi) for q in sec_quat], axis=0)

    print("=" * 76)
    print(f"G1 Sim2Real Telemetry Diagnostics [{robot_model}] : {log_path}")
    print("-" * 76)
    print(f"  Samples / Wall Duration      : {n_samples} steps / {float(wall_time[-1] - wall_time[0]):.2f} s")
    print(
        f"  Loop dt [mean, max]      [ms]: [{mean_dt * 1e3:.2f}, {float(np.max(valid_dt)) * 1e3 if len(valid_dt) else 0.0:.2f}]"
    )
    if np.any(pol_mask):
        pol_inf = infer_dt[pol_mask] * 1e3
        print(f"  Policy Infer [mean, max] [ms]: [{float(np.mean(pol_inf)):.2f}, {float(np.max(pol_inf)):.2f}]")
    tick_diffs = np.diff(tick)
    print(
        f"  LowState Age [mean, max] [ms]: [{float(np.mean(low_age)) * 1e3:.2f}, {float(np.max(low_age)) * 1e3:.2f}], "
        f"static_ticks={int(np.sum(tick_diffs == 0))}"
    )
    print(
        f"  Sport/Odom/SecIMU Fresh  [%] : sport={float(np.mean((sport_age >= 0.0) & (sport_age <= 0.15)) * 100.0):.1f}%, "
        f"odom={float(np.mean((odom_age >= 0.0) & (odom_age <= 0.15)) * 100.0):.1f}%, "
        f"sec_imu={float(np.mean((sec_age >= 0.0) & (sec_age <= 0.15)) * 100.0):.1f}%"
    )
    if include_actor_lin_vel:
        print(
            f"  Actor lin_vel Source     [%] : zero={float(np.mean(lv_src == LIN_VEL_CODE_ZERO) * 100.0):.1f}%, "
            f"sport={float(np.mean(lv_src == LIN_VEL_CODE_SPORTMODE) * 100.0):.1f}%, "
            f"odom={float(np.mean(lv_src == LIN_VEL_CODE_ODOM) * 100.0):.1f}% (LEGACY lin_vel active)"
        )
    else:
        print("  Actor lin_vel Usage          : excluded (Asymmetric Actor-Critic; Critic-only privileged)")

    if np.any(def_mask):
        def_rpy = rpy_deg[def_mask]
        tail_n = max(1, len(def_rpy) // 3)
        print(
            f"  DEFAULT_POS Roll/Pitch  [deg]: mean=[{float(np.mean(def_rpy[-tail_n:, 0])):+.2f}, {float(np.mean(def_rpy[-tail_n:, 1])):+.2f}]"
        )
    if np.any(pol_mask):
        pol_rpy = rpy_deg[pol_mask]
        f_r, pp_r = _dominant_freq_hz(pol_rpy[:, 0], mean_dt)
        f_p, pp_p = _dominant_freq_hz(pol_rpy[:, 1], mean_dt)
        print(
            f"  POLICY Roll  [pp, freq]      : {pp_r:.2f} deg @ {f_r:.2f} Hz | std={float(np.std(pol_rpy[:, 0])):.2f} deg"
        )
        print(
            f"  POLICY Pitch [pp, freq]      : {pp_p:.2f} deg @ {f_p:.2f} Hz | std={float(np.std(pol_rpy[:, 1])):.2f} deg"
        )
        if np.any((sec_age[pol_mask] >= 0.0) & (sec_age[pol_mask] <= 0.15)):
            diff_rp = sec_rpy_deg[pol_mask, :2] - pol_rpy[:, :2]
            print(
                f"  Torso-Pelvis IMU Diff   [deg]: mean=[{float(np.mean(diff_rp[:, 0])):+.2f}, {float(np.mean(diff_rp[:, 1])):+.2f}]"
            )
        print(
            f"  POLICY Gyro RMS [x,y,z][rad/s]: [{float(np.sqrt(np.mean(imu_gyro[pol_mask, 0] ** 2))):.3f}, "
            f"{float(np.sqrt(np.mean(imu_gyro[pol_mask, 1] ** 2))):.3f}, {float(np.sqrt(np.mean(imu_gyro[pol_mask, 2] ** 2))):.3f}]"
        )
        if enable_height_cmd and cmd_height is not None:
            pol_h = cmd_height[pol_mask]
            print(
                f"  POLICY Height Cmd [min, max][m]: [{float(np.min(pol_h)):.3f}, {float(np.max(pol_h)):.3f}] "
                f"(mean={float(np.mean(pol_h)):.3f})"
            )

        print("-" * 76)
        print("  Per-Joint RUNNING_POLICY Summary (def -> mean_q, track_rmse, |act|>=9.9, drop, |tau|_max)")
        for idx, jname in enumerate(joint_names):
            if not any(
                k in jname for k in ("hip_pitch", "hip_roll", "knee", "ankle", "waist_yaw", "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
            ):
                continue
            q_pol = dof_pos[pol_mask, idx]
            dq_pol = dof_vel[pol_mask, idx]
            tgt_pol = target_q[pol_mask, idx]
            tau_pol = dof_tau[pol_mask, idx]
            pred_pol = float(kp_arr[idx]) * (tgt_pol - q_pol) - float(kd_arr[idx]) * dq_pol
            drop_pct = float(np.mean((np.abs(pred_pol) > 10.0) & (np.abs(tau_pol) < 1.0)) * 100.0)
            rmse_q = float(np.sqrt(np.mean((tgt_pol - q_pol) ** 2)))
            if idx in act_col_map:
                act_pol = raw_act[pol_mask, act_col_map[idx]]
                sat_pct = float(np.mean(np.abs(act_pol) >= 9.9) * 100.0)
            else:
                sat_pct = 0.0
            tau_max = float(np.max(np.abs(tau_pol)))
            print(
                f"    {jname:27s}: def={default_q[idx]:+.3f}, mean_q={float(np.mean(q_pol)):+.3f}, "
                f"rmse={rmse_q:.3f}, sat={sat_pct:5.1f}%, drop={drop_pct:5.1f}%, tau_max={tau_max:5.2f} Nm"
            )
    print("=" * 76)
    return 0


def _resolve_dds_participant(domain_id: int) -> Any:
    """``ChannelFactory`` が初期化した共有 ``DomainParticipant`` を取得する．"""
    factory = ChannelFactory()
    participant = getattr(factory, "_ChannelFactory__participant", None)
    if participant is None:
        raise RuntimeError(f"ChannelFactory participant is not initialized for domain_id={domain_id}.")
    return participant


class _KeepLastPoller:
    """CycloneDDS ``DataReader(KeepLast(1))`` から 50 Hz 周期で最新 1 サンプルのみ非ブロッキング取得する．"""

    def __init__(self, participant: Any, topic_name: str, msg_type: Any, max_take: int = 8) -> None:
        self.topic_name = topic_name
        self.max_take = max(1, int(max_take))
        self._topic = Topic(participant, topic_name, msg_type)
        self._reader: DataReader | None = DataReader(
            participant,
            self._topic,
            qos=Qos(Policy.History.KeepLast(1), Policy.Reliability.BestEffort),
        )

    def poll_latest(self) -> Any | None:
        """受信済みサンプルをドレインし最新 1 件（未着時は ``None``）を返す．"""
        if self._reader is None:
            return None
        samples = self._reader.take(self.max_take)
        latest = None
        for sample in samples:
            if not isinstance(sample, InvalidSample):
                latest = sample
        return latest

    def close(self) -> None:
        """``DataReader`` を安全に解放する（終了時 ``take sample error`` 出力を抑止）．"""
        self._reader = None


class G1RealDeployer:
    """Unitree SDK2 Python を用いた Unitree G1 Sim2Real 安全デプロイ制御器．"""

    def __init__(
        self,
        robot_model: str,
        robot_cfg_path: Path,
        env_cfg_path: Path,
        train_cfg_path: Path | None,
        checkpoint_path: Path,
        interface: str,
        domain_id: int,
        device: str = "cpu",
        cpu_threads: int = 1,
        control_dt: float = 0.02,
        init_duration: float = 3.0,
        kp_scale: float = 1.0,
        kd_scale: float = 1.0,
        action_scale_mult: float = 1.0,
        max_cmd: tuple[float, float, float] | None = None,
        max_tilt_deg: float = 45.0,
        state_timeout_s: float = 0.25,
        lin_vel_source: str = "auto",
        skip_motion_switcher: bool = False,
        dry_run_lo: bool = False,
        dry_run_duration: float = 5.0,
        dry_run_cmd: tuple[float, float, float] = (0.4, 0.0, 0.0),
        height_rate: float = 0.15,
        dry_run_height: float | None = None,
        log_dir: Path | None = None,
        project_root: Path | None = None,
    ) -> None:
        if dry_run_lo and interface != "lo":
            raise ValueError(
                f"--dry_run_lo is strictly restricted to loopback interface 'lo' (got '{interface}')."
            )

        self.robot_model = robot_model
        self.interface = interface
        self.domain_id = int(domain_id)
        self.control_dt = float(control_dt)
        self.init_duration = max(0.5, float(init_duration))
        self.max_tilt_deg = float(max_tilt_deg)
        self.state_timeout_s = float(state_timeout_s)
        self.lin_vel_source = lin_vel_source
        self.skip_motion_switcher = bool(skip_motion_switcher)
        self.dry_run_lo = bool(dry_run_lo)
        self.dry_run_duration = float(dry_run_duration)
        self.dry_run_cmd = np.asarray(dry_run_cmd, dtype=np.float64)
        self.height_rate = max(0.01, float(height_rate))
        self.dry_run_height = None if dry_run_height is None else float(dry_run_height)

        with robot_cfg_path.open(encoding="utf-8") as stream:
            self.robot_cfg: dict[str, Any] = yaml.safe_load(stream)
        with env_cfg_path.open(encoding="utf-8") as stream:
            self.env_cfg: dict[str, Any] = yaml.safe_load(stream)
        self.max_cmd, self.min_vx = WirelessRemoteParser.resolve_velocity_limits(self.env_cfg, max_cmd)
        train_cfg: dict[str, Any] = {}
        if train_cfg_path is not None and train_cfg_path.exists():
            with train_cfg_path.open(encoding="utf-8") as stream:
                train_cfg = yaml.safe_load(stream) or {}

        self.joint_names: list[str] = list(self.robot_cfg["joint_names"])
        self.num_dofs = len(self.joint_names)
        self.leg_indices: list[int] = [
            idx for idx, name in enumerate(self.joint_names) if any(k in name for k in ("hip_", "knee", "ankle_"))
        ]
        self.arm_indices: list[int] = [idx for idx in range(self.num_dofs) if idx not in self.leg_indices]
        self.control_scope = str(self.env_cfg.get("control_scope", "full_body")).strip().lower()
        if self.control_scope not in ("full_body", "lower_body"):
            raise ValueError(f"Unsupported control_scope '{self.control_scope}' in env config.")
        self.policy_action_indices = np.asarray(
            self.leg_indices if self.control_scope == "lower_body" else list(range(self.num_dofs)),
            dtype=np.int32,
        )
        self.num_actions = int(len(self.policy_action_indices))
        self.dds_slots = np.array([G1_CANONICAL_JOINT_SLOTS[name] for name in self.joint_names], dtype=np.int32)
        self.inactive_slots = sorted(set(range(G1_NUM_MOTORS)) - set(self.dds_slots.tolist()))

        self.history_len = int(self.env_cfg.get("history_len", 5))
        obs_cfg = self.env_cfg.get("obs", {})
        self.include_actor_lin_vel = bool(obs_cfg.get("include_actor_lin_vel", False))
        self.include_upper_body_obs = bool(obs_cfg.get("include_upper_body_obs", False))
        height_cfg = self.env_cfg.get("height_commands", {})
        self.enable_height_cmd = bool(height_cfg.get("enabled", False))
        pitch_cfg = self.env_cfg.get("pitch_commands", {})
        self.enable_pitch_cmd = bool(pitch_cfg.get("enabled", False))
        p_range = pitch_cfg.get("pelvis_pitch", [-0.25, 0.61])
        self.pitch_min = float(p_range[0])
        self.pitch_max = max(self.pitch_min, float(p_range[1]))
        self.deep_min_pitch = float(pitch_cfg.get("deep_min_pitch", 0.55))
        self.pitch_rate = 0.50
        self.pitch_goal = 0.0
        self.pitch_cmd = 0.0
        self.abs_max_pitch_deg = float(self.env_cfg.get("deploy_abs_max_pitch_deg", 65.0))
        gait_cfg = self.env_cfg.get("gait", {})
        self.nominal_base_height = float(gait_cfg.get("nominal_base_height", 0.78))
        h_range = height_cfg.get("base_height", [0.55, 0.78])
        self.height_min = float(h_range[0])
        self.height_max = float(h_range[1])
        self.walk_min_height = float(height_cfg.get("walk_min_height", self.height_min))
        self.kneel_enabled = bool(height_cfg.get("kneel_enabled", False))
        self.kneel_threshold_height = float(height_cfg.get("kneel_threshold_height", min(self.walk_min_height, 0.35)))
        self.kneel_exit_hysteresis = float(height_cfg.get("kneel_exit_hysteresis", 0.02))
        self.kneel_knee_height_offset = float(height_cfg.get("kneel_knee_height_offset", 0.066))
        self.kneel_ref_slew_rate = float(height_cfg.get("kneel_ref_slew_rate", 2.5))
        self.kneel_pitch_blend_height = float(
            pitch_cfg.get("kneel_pitch_blend_height", max(self.height_min, self.kneel_threshold_height - 0.03))
        )
        self.kneel_min_pitch_start = float(pitch_cfg.get("kneel_min_pitch_start", 0.26))
        self.kneel_min_pitch_end = float(pitch_cfg.get("kneel_min_pitch_end", 0.14))
        self.kneel_side: float = 1.0
        self._is_kneeling_latched: bool = False
        self.height_goal = self.nominal_base_height
        self.height_cmd = self.nominal_base_height

        cmd_dim = 3 + (1 if self.enable_height_cmd else 0) + (1 if self.enable_pitch_cmd else 0)
        lv_dim = 3 if self.include_actor_lin_vel else 0
        self.single_obs_dim = cmd_dim + 6 + lv_dim + 3 * self.num_actions + 4
        self.num_obs = self.single_obs_dim * self.history_len

        default_angles = self.robot_cfg.get("default_joint_angles", {})
        self.default_dof_pos = np.array(
            [float(default_angles.get(name, 0.0)) for name in self.joint_names],
            dtype=np.float64,
        )
        self._curr_ref_dof_pos = self.default_dof_pos.copy()
        self.kp = (
            _resolve_joint_param_array(
                self.joint_names,
                self.robot_cfg.get("joint_kp", {}),
                float(self.robot_cfg.get("default_kp", 100.0)),
            )
            * float(kp_scale)
        )
        self.kd = (
            _resolve_joint_param_array(
                self.joint_names,
                self.robot_cfg.get("joint_kd", {}),
                float(self.robot_cfg.get("default_kd", 2.0)),
            )
            * float(kd_scale)
        )
        self.damping_kd = _resolve_joint_param_array(
            self.joint_names,
            {"hip": 5.0, "knee": 6.0, "ankle": 2.0, "waist": 5.0, "shoulder": 2.0, "elbow": 2.0, "wrist": 1.0},
            2.0,
        )
        self.action_scales = (
            _resolve_joint_param_array(
                self.joint_names,
                self.robot_cfg.get("joint_action_scales", {}),
                float(self.robot_cfg.get("default_action_scale", 0.22)),
            )
            * float(action_scale_mult)
        )

        root = project_root or robot_cfg_path.resolve().parent.parent.parent
        mjcf_rel = str(self.robot_cfg.get("mjcf_path", ""))
        self.dof_lower, self.dof_upper = _load_joint_limits_from_mjcf(
            _resolve_path(root, mjcf_rel) if mjcf_rel else root / "missing.xml",
            self.joint_names,
        )

        obs_scales = self.env_cfg.get("obs_scales", {})
        self.cmd_scale = float(obs_scales.get("commands", 1.0))
        self.lin_vel_scale = float(obs_scales.get("lin_vel", 2.0))
        self.ang_vel_scale = float(obs_scales.get("ang_vel", 0.25))
        self.dof_pos_scale = float(obs_scales.get("dof_pos", 1.0))
        self.dof_vel_scale = float(obs_scales.get("dof_vel", 0.05))
        gait_cfg = self.env_cfg.get("gait", {})
        period = float(gait_cfg.get("period", 0.6))
        self.gait_freq = float(gait_cfg.get("frequency", 1.0 / max(1e-6, period)))

        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.cpu_threads = max(1, int(cpu_threads))
        if self.device.type == "cpu":
            torch.set_num_threads(self.cpu_threads)
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
        self.policy, obs_dim, act_dim = load_actor_policy(checkpoint_path, train_cfg=train_cfg, device=self.device)
        if act_dim == len(self.leg_indices):
            self.control_scope = "lower_body"
            self.policy_action_indices = np.asarray(self.leg_indices, dtype=np.int32)
        elif act_dim == self.num_dofs:
            self.control_scope = "full_body"
            self.policy_action_indices = np.arange(self.num_dofs, dtype=np.int32)
        else:
            raise ValueError(
                f"Checkpoint action dim ({act_dim}) mismatch {self.robot_model} "
                f"(expected {self.num_dofs} for full_body or {len(self.leg_indices)} for lower_body)."
            )
        self.num_actions = int(act_dim)

        if obs_dim % self.history_len != 0:
            raise ValueError(
                f"Checkpoint obs_dim ({obs_dim}) is not divisible by history_len={self.history_len}."
            )
        single_dim = obs_dim // self.history_len
        rem = single_dim - 3 * self.num_actions
        dim_map: dict[int, tuple[bool, bool, bool]] = {
            13: (False, False, False),
            14: (True, False, False),
            15: (True, True, False),
            16: (False, False, True),
            17: (True, False, True),
            18: (True, True, True),
        }
        n_upper = len(self.arm_indices) if self.control_scope == "lower_body" else 0
        if rem in dim_map:
            self.include_upper_body_obs = False
            self.enable_height_cmd, self.enable_pitch_cmd, self.include_actor_lin_vel = dim_map[rem]
        elif n_upper > 0 and (rem - n_upper) in dim_map:
            self.include_upper_body_obs = True
            self.enable_height_cmd, self.enable_pitch_cmd, self.include_actor_lin_vel = dim_map[rem - n_upper]
        else:
            expected = [(k + 3 * self.num_actions) * self.history_len for k in sorted(dim_map)]
            if n_upper > 0:
                expected += [(k + n_upper + 3 * self.num_actions) * self.history_len for k in sorted(dim_map)]
            raise ValueError(
                f"Checkpoint dims ({obs_dim} -> {act_dim}) mismatch {self.robot_model} "
                f"({expected} -> {self.num_actions})."
            )
        if self.include_actor_lin_vel:
            print(
                f"CAUTION: Legacy checkpoint expects actor lin_vel (obs_dim={obs_dim}); "
                "real G1 may lack sportmode/odom and fall back to zero lin_vel.",
                file=sys.stderr,
            )
        want_height_cmd = bool(height_cfg.get("enabled", False))
        want_pitch_cmd = bool(pitch_cfg.get("enabled", False))
        if (want_height_cmd and not self.enable_height_cmd) or (want_pitch_cmd and not self.enable_pitch_cmd):
            print(
                f"CAUTION: Checkpoint (obs_dim={obs_dim}, act_dim={act_dim}) does not support "
                f"height_cmd={want_height_cmd}/pitch_cmd={want_pitch_cmd} enabled in env config "
                f"(resolved: height_cmd={self.enable_height_cmd}, pitch_cmd={self.enable_pitch_cmd}).",
                file=sys.stderr,
            )
        self.single_obs_dim = single_dim
        self.num_obs = self.single_obs_dim * self.history_len

        self.crc = CRC()
        self.remote_parser = WirelessRemoteParser()
        self._stop_requested = False

        self.low_state_count = 0
        self.low_state_tick = 0
        self.last_low_state_mono = 0.0
        self.mode_machine = 0
        self.base_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.imu_rpy = np.zeros(3, dtype=np.float64)
        self.local_ang_vel = np.zeros(3, dtype=np.float64)
        self.imu_acc = np.zeros(3, dtype=np.float64)
        self.dof_pos = self.default_dof_pos.copy()
        self.dof_vel = np.zeros(self.num_dofs, dtype=np.float64)
        self.dof_tau_est = np.zeros(self.num_dofs, dtype=np.float64)
        self.remote_state = RemoteState()

        self.sport_vel_world = np.zeros(3, dtype=np.float64)
        self.sport_vel_mono = 0.0
        self.odom_vel_world = np.zeros(3, dtype=np.float64)
        self.odom_vel_mono = 0.0
        self.sec_imu_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.sec_imu_gyro = np.zeros(3, dtype=np.float64)
        self.sec_imu_mono = 0.0
        self._warned_zero_lin_vel = False

        self.state = DeployState.ZERO_TORQUE
        self.last_actions = np.zeros(self.num_actions, dtype=np.float64)
        self.target_dof_pos = self.default_dof_pos.copy()
        self.gait_phase = 0.0
        self.obs_history = np.zeros((self.history_len, self.single_obs_dim), dtype=np.float32)

        self.log_dir = log_dir
        self.recorder = (
            TelemetryRecorder(
                self.robot_model,
                self.joint_names,
                self.kp,
                self.kd,
                self.default_dof_pos,
                include_actor_lin_vel=self.include_actor_lin_vel,
                policy_action_indices=self.policy_action_indices,
                enable_height_cmd=self.enable_height_cmd,
                enable_pitch_cmd=self.enable_pitch_cmd,
            )
            if log_dir is not None
            else None
        )

        # rt/arm_sdk 別プロセス上肢制御状態（脚 0..11 は絶対保護，23-DOF では slot 13 無視＆slot 14 -> pitch_cmd 転送）
        self.arm_sdk_poller: _KeepLastPoller | None = None
        self.arm_sdk_timeout_s = 0.50
        self.arm_sdk_fade_rate = 2.0
        self.arm_sdk_slew_rate = 2.0
        self.arm_sdk_target_weight = 0.0
        self.arm_sdk_alpha = 0.0
        self.arm_sdk_last_mono = -1e9
        self.arm_sdk_goal_q = self.default_dof_pos.copy()
        self.arm_sdk_cmd_q = self.default_dof_pos.copy()
        self.arm_sdk_slot_active = np.zeros(self.num_dofs, dtype=bool)
        self.arm_sdk_ext_pitch_active = False
        self.arm_sdk_ext_pitch_goal = 0.0
        self._arm_sdk_driving_pitch = False
        self._arm_sdk_policy_slot_set = {int(self.dds_slots[i]) for i in self.policy_action_indices}
        self._arm_sdk_equipped_slot_to_idx = {int(s): idx for idx, s in enumerate(self.dds_slots)}

        self.low_cmd = HGLowCmdDefault()
        self.low_cmd_pub: ChannelPublisher | None = None
        self.low_state_poller: _KeepLastPoller | None = None
        self.sport_poller: _KeepLastPoller | None = None
        self.odom_poller: _KeepLastPoller | None = None
        self.sec_imu_poller: _KeepLastPoller | None = None
        self.sent_cmd_count = 0

        self._warmup_policy()

    def _warmup_policy(self) -> None:
        """CUDA 等デバイス上の初回推論カーネル構築遅延を防ぐ事前ウォームアップ推論．"""
        dummy_obs = torch.zeros((1, self.num_obs), device=self.device, dtype=torch.float32)
        with torch.no_grad():
            for _ in range(5):
                _ = self.policy(dummy_obs)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _apply_low_state(self, msg: HGLowState_, rx_mono: float) -> None:
        self.low_state_count += 1
        self.low_state_tick = int(msg.tick)
        self.last_low_state_mono = rx_mono
        self.mode_machine = int(msg.mode_machine)
        self.base_quat = np.array([float(msg.imu_state.quaternion[k]) for k in range(4)], dtype=np.float64)
        self.imu_rpy = np.array([float(msg.imu_state.rpy[k]) for k in range(3)], dtype=np.float64)
        self.local_ang_vel = np.array([float(msg.imu_state.gyroscope[k]) for k in range(3)], dtype=np.float64)
        self.imu_acc = np.array([float(msg.imu_state.accelerometer[k]) for k in range(3)], dtype=np.float64)
        for idx, slot in enumerate(self.dds_slots):
            ms = msg.motor_state[int(slot)]
            self.dof_pos[idx] = float(ms.q)
            self.dof_vel[idx] = float(ms.dq)
            self.dof_tau_est[idx] = float(ms.tau_est)
        self.remote_state = self.remote_parser.parse(msg.wireless_remote)

    def _poll_dds_state(self) -> bool:
        """``KeepLast(1)`` リーダ群から最新 DDS メッセージのみ非ブロッキング取り込みする．"""
        got_low_state = False
        if self.low_state_poller is not None:
            low_msg = self.low_state_poller.poll_latest()
            if low_msg is not None:
                self._apply_low_state(low_msg, time.monotonic())
                got_low_state = True

        if self.sport_poller is not None:
            sport_msg = self.sport_poller.poll_latest()
            if sport_msg is not None:
                self.sport_vel_world = np.array([float(sport_msg.velocity[k]) for k in range(3)], dtype=np.float64)
                self.sport_vel_mono = time.monotonic()

        if self.odom_poller is not None:
            odom_msg = self.odom_poller.poll_latest()
            if odom_msg is not None:
                self.odom_vel_world = np.array([float(odom_msg.velocity[k]) for k in range(3)], dtype=np.float64)
                self.odom_vel_mono = time.monotonic()

        if self.sec_imu_poller is not None:
            sec_msg = self.sec_imu_poller.poll_latest()
            if sec_msg is not None:
                self.sec_imu_quat = np.array([float(sec_msg.quaternion[k]) for k in range(4)], dtype=np.float64)
                self.sec_imu_gyro = np.array([float(sec_msg.gyroscope[k]) for k in range(3)], dtype=np.float64)
                self.sec_imu_mono = time.monotonic()

        if self.arm_sdk_poller is not None:
            arm_msg = self.arm_sdk_poller.poll_latest()
            if arm_msg is not None:
                self.apply_arm_sdk_msg(arm_msg, time.monotonic())

        return got_low_state

    def apply_arm_sdk_msg(self, msg: Any, rx_mono: float) -> None:
        """受信した ``rt/arm_sdk`` (``LowCmd_``) から上肢目標角・重み・仮想胴体ピッチを取り込む．"""
        raw_weight = float(msg.motor_cmd[G1_ARM_SDK_WEIGHT_SLOT].q)
        self.arm_sdk_target_weight = float(np.clip(raw_weight, 0.0, 1.0))
        self.arm_sdk_last_mono = float(rx_mono)

        for slot, idx in self._arm_sdk_equipped_slot_to_idx.items():
            if slot in self._arm_sdk_policy_slot_set:
                continue
            mc = msg.motor_cmd[slot]
            if float(mc.kp) > 0.0 or int(mc.mode) != 0:
                lo = float(self.dof_lower[idx])
                hi = float(self.dof_upper[idx])
                self.arm_sdk_goal_q[idx] = float(np.clip(float(mc.q), lo, hi))
                self.arm_sdk_slot_active[idx] = True
            else:
                self.arm_sdk_slot_active[idx] = False

        if 14 not in self._arm_sdk_equipped_slot_to_idx:
            mc14 = msg.motor_cmd[14]
            if float(mc14.kp) > 0.0 or int(mc14.mode) != 0 or abs(float(mc14.q)) > 1e-6:
                self.arm_sdk_ext_pitch_active = True
                self.arm_sdk_ext_pitch_goal = float(np.clip(float(mc14.q), self.pitch_min, self.pitch_max))
            else:
                self.arm_sdk_ext_pitch_active = False
                self.arm_sdk_ext_pitch_goal = 0.0

    def step_arm_sdk_state(self, now_mono: float, dt: float) -> float:
        """``rt/arm_sdk`` の鮮度・フェード重み・関節目標スルーレートおよび ``pitch_goal`` を 1 ステップ更新する．"""
        dt_pos = max(0.0, float(dt))
        is_fresh = (float(now_mono) - self.arm_sdk_last_mono) <= self.arm_sdk_timeout_s
        tgt_alpha = self.arm_sdk_target_weight if is_fresh else 0.0
        max_alpha_step = self.arm_sdk_fade_rate * dt_pos
        self.arm_sdk_alpha = float(
            np.clip(self.arm_sdk_alpha + np.clip(tgt_alpha - self.arm_sdk_alpha, -max_alpha_step, max_alpha_step), 0.0, 1.0)
        )
        alpha = self.arm_sdk_alpha
        max_j_step = self.arm_sdk_slew_rate * dt_pos
        for slot, idx in self._arm_sdk_equipped_slot_to_idx.items():
            if slot in self._arm_sdk_policy_slot_set:
                continue
            goal_val = float(self.arm_sdk_goal_q[idx]) if (is_fresh and self.arm_sdk_slot_active[idx]) else float(
                self.default_dof_pos[idx]
            )
            self.arm_sdk_cmd_q[idx] += float(np.clip(goal_val - self.arm_sdk_cmd_q[idx], -max_j_step, max_j_step))

        if 14 not in self._arm_sdk_equipped_slot_to_idx and self.enable_pitch_cmd:
            if alpha > 1e-6 and is_fresh and self.arm_sdk_ext_pitch_active:
                self.pitch_goal = float(alpha * self.arm_sdk_ext_pitch_goal)
                self._arm_sdk_driving_pitch = True
            elif self._arm_sdk_driving_pitch:
                self.pitch_goal = 0.0
                self._arm_sdk_driving_pitch = False
        return alpha

    def apply_arm_sdk_upper_blend(self, target_q: np.ndarray) -> np.ndarray:
        """``step_arm_sdk_state`` 更新済み状態で上肢目標角を ``target_q`` へ線形ブレンドする（脚不変）．"""
        out = np.asarray(target_q, dtype=np.float64).copy()
        alpha = float(self.arm_sdk_alpha)
        if alpha <= 1e-6:
            return out
        for slot, idx in self._arm_sdk_equipped_slot_to_idx.items():
            if slot in self._arm_sdk_policy_slot_set:
                continue
            if idx < len(out):
                out[idx] = (1.0 - alpha) * out[idx] + alpha * float(self.arm_sdk_cmd_q[idx])
        return out

    def blend_upper_body(self, target_q: np.ndarray, now_mono: float, dt: float) -> np.ndarray:
        """``rt/arm_sdk`` の上肢指令をタイムアウト・フェード付きでブレンドする統合ヘルパ（テスト・単発呼出用）．"""
        self.step_arm_sdk_state(now_mono, dt)
        return self.apply_arm_sdk_upper_blend(target_q)

    def release_high_level_mode(self) -> None:
        """実機の既存スポーツ／高レベルモードを解放し，Low-Level 制御権限を取得する．"""
        if self.skip_motion_switcher:
            print("Skipping MotionSwitcher release (--skip_motion_switcher enabled).")
            return

        msc = MotionSwitcherClient()
        msc.SetTimeout(5.0)
        msc.Init()
        code, result = msc.CheckMode()
        while code == 0 and isinstance(result, dict) and result.get("name"):
            print(f"Releasing active G1 mode '{result.get('name')}' via MotionSwitcher...")
            msc.ReleaseMode()
            time.sleep(0.5)
            code, result = msc.CheckMode()
        print("MotionSwitcher ready (Low-Level control unlocked).")

    def init_dds(self) -> None:
        """CycloneDDS チャネルを初期化し ``rt/lowstate`` 初回サンプル受信まで待機する．"""
        ChannelFactoryInitialize(self.domain_id, self.interface)
        self.release_high_level_mode()

        self.low_cmd_pub = ChannelPublisher(TOPIC_LOWCMD, HGLowCmd_)
        self.low_cmd_pub.Init()

        participant = _resolve_dds_participant(self.domain_id)
        self.low_state_poller = _KeepLastPoller(participant, TOPIC_LOWSTATE, HGLowState_)
        if self.include_actor_lin_vel:
            self.sport_poller = _KeepLastPoller(participant, TOPIC_SPORTMODE, SportModeState_)
            self.odom_poller = _KeepLastPoller(participant, TOPIC_ODOMMODE, SportModeState_)
        self.sec_imu_poller = _KeepLastPoller(participant, TOPIC_SECONDARY_IMU, HGIMUState_)
        self.arm_sdk_poller = _KeepLastPoller(participant, TOPIC_ARM_SDK, HGLowCmd_)

        wait_start = time.monotonic()
        while time.monotonic() - wait_start < 5.0:
            if self._poll_dds_state() and self.low_state_count > 0:
                return
            time.sleep(0.02)
        raise RuntimeError(
            f"Timed out waiting for '{TOPIC_LOWSTATE}' on interface='{self.interface}', domain_id={self.domain_id}."
        )

    def _resolve_local_lin_vel(self, base_quat: np.ndarray, now_mono: float) -> tuple[np.ndarray, int]:
        """設定と受信鮮度に基づきベース局所線形速度 [vx, vy, vz] とソース識別コードを返す．"""
        fresh_limit = 0.15
        if self.lin_vel_source == "zero":
            return np.zeros(3, dtype=np.float64), LIN_VEL_CODE_ZERO
        if (
            self.lin_vel_source in ("auto", "sportmode")
            and self.sport_vel_mono > 0.0
            and (now_mono - self.sport_vel_mono) <= fresh_limit
        ):
            return quat_rotate_inverse_np(base_quat, self.sport_vel_world), LIN_VEL_CODE_SPORTMODE
        if (
            self.lin_vel_source in ("auto", "odom")
            and self.odom_vel_mono > 0.0
            and (now_mono - self.odom_vel_mono) <= fresh_limit
        ):
            return quat_rotate_inverse_np(base_quat, self.odom_vel_world), LIN_VEL_CODE_ODOM
        if self.include_actor_lin_vel and not self._warned_zero_lin_vel and self.state != DeployState.ZERO_TORQUE:
            print(
                f"WARNING: No fresh velocity on '{TOPIC_SPORTMODE}'/'{TOPIC_ODOMMODE}'; using zero lin_vel fallback.",
            )
            self._warned_zero_lin_vel = True
        return np.zeros(3, dtype=np.float64), LIN_VEL_CODE_ZERO

    def build_single_obs(
        self,
        command: np.ndarray,
        base_quat: np.ndarray,
        local_lin_vel: np.ndarray,
        local_ang_vel: np.ndarray,
        dof_pos: np.ndarray,
        dof_vel: np.ndarray,
        target_height: float | None = None,
        target_pitch: float | None = None,
    ) -> np.ndarray:
        """実機センサ値から 1 フレーム Actor 観測ベクトルを構築する．"""
        projected_gravity = get_gravity_orientation_np(base_quat)
        cmd = np.asarray(command, dtype=np.float64).reshape(3)
        h_val = self.height_cmd if target_height is None else float(target_height)
        p_val = self.pitch_cmd if target_pitch is None else float(target_pitch)
        self._is_kneeling_latched = update_g1_kneel_latch(
            self._is_kneeling_latched,
            h_val,
            enable_height_cmd=self.enable_height_cmd,
            kneel_enabled=self.kneel_enabled,
            kneel_threshold_height=self.kneel_threshold_height,
            kneel_exit_hysteresis=self.kneel_exit_hysteresis,
        )
        clock = compute_g1_gait_clock(
            cmd,
            self.gait_phase,
            is_kneeling=self._is_kneeling_latched,
            kneel_side=self.kneel_side,
        )

        act_idx = self.policy_action_indices
        parts = [cmd * self.cmd_scale]
        if self.enable_height_cmd:
            parts.append(np.array([h_val - self.nominal_base_height], dtype=np.float64))
        if self.enable_pitch_cmd:
            parts.append(np.array([p_val], dtype=np.float64))
        parts.extend(
            [
                projected_gravity,
                local_ang_vel * self.ang_vel_scale,
            ]
        )
        if self.include_actor_lin_vel:
            parts.append(local_lin_vel * self.lin_vel_scale)
        parts.extend(
            [
                (dof_pos[act_idx] - self.default_dof_pos[act_idx]) * self.dof_pos_scale,
                dof_vel[act_idx] * self.dof_vel_scale,
                self.last_actions,
            ]
        )
        if self.include_upper_body_obs and len(self.arm_indices) > 0:
            arm_idx = np.asarray(self.arm_indices, dtype=np.intp)
            parts.append((dof_pos[arm_idx] - self.default_dof_pos[arm_idx]) * self.dof_pos_scale)
        parts.append(clock)
        return np.concatenate(parts).astype(np.float32)

    def pack_motor_cmd(
        self,
        target_q: np.ndarray | None,
        kp_arr: np.ndarray | None,
        kd_arr: np.ndarray | None,
        active: bool = True,
    ) -> HGLowCmd_:
        """29 スロット ``LowCmd_`` を構築しダミースロット無効化＋``CRC()`` を計算する．"""
        cmd = self.low_cmd
        cmd.mode_pr = MODE_PR
        cmd.mode_machine = self.mode_machine

        for slot in self.inactive_slots:
            mc = cmd.motor_cmd[slot]
            mc.mode = 0
            mc.q = 0.0
            mc.dq = 0.0
            mc.tau = 0.0
            mc.kp = 0.0
            mc.kd = 0.0

        for idx, slot in enumerate(self.dds_slots):
            mc = cmd.motor_cmd[int(slot)]
            # 公式 unitree_rl_gym (init_cmd_hg + create_zero_cmd) 準拠で有効軸は mode=1 を維持
            mc.mode = 1
            if not active:
                mc.q = 0.0
                mc.dq = 0.0
                mc.tau = 0.0
                mc.kp = 0.0
                mc.kd = 0.0
            else:
                mc.q = float(target_q[idx]) if target_q is not None else 0.0
                mc.dq = 0.0
                mc.tau = 0.0
                mc.kp = float(kp_arr[idx]) if kp_arr is not None else 0.0
                mc.kd = float(kd_arr[idx]) if kd_arr is not None else 0.0

        cmd.crc = self.crc.Crc(cmd)
        return cmd

    def _publish_cmd(self, cmd: HGLowCmd_) -> None:
        if self.low_cmd_pub is not None:
            self.low_cmd_pub.Write(cmd)
            self.sent_cmd_count += 1

    def _is_upright(self, base_quat: np.ndarray, target_pitch_rad: float = 0.0) -> tuple[bool, float, float]:
        """ロール絶対値および（目標ピッチ基準）ピッチ偏差が許容範囲内か判定する．"""
        rpy_deg = quat_to_rpy_np(base_quat) * (180.0 / math.pi)
        roll_deg = abs(float(rpy_deg[0]))
        signed_pitch_deg = float(rpy_deg[1])
        rel_pitch_deg = abs(signed_pitch_deg - math.degrees(float(target_pitch_rad)))
        ok = (
            roll_deg <= self.max_tilt_deg
            and rel_pitch_deg <= self.max_tilt_deg
            and abs(signed_pitch_deg) <= self.abs_max_pitch_deg
        )
        return ok, roll_deg, abs(signed_pitch_deg)

    def check_safety(self, base_quat: np.ndarray, last_state_mono: float, now_mono: float) -> str | None:
        """受信途絶ウォッチドッグおよび歩行中の姿勢角超過を検査する（正常時は ``None``）．"""
        if self.state in (DeployState.DEFAULT_POS, DeployState.RUNNING_POLICY):
            if (now_mono - last_state_mono) > self.state_timeout_s:
                return f"LowState timeout ({now_mono - last_state_mono:.3f}s > {self.state_timeout_s:.3f}s)"
        # DEFAULT_POS は仰向けからの立ち上げ・持ち上げ待機を許容するため，傾斜遮断は RUNNING_POLICY のみ適用
        if self.state == DeployState.RUNNING_POLICY:
            target_pitch = self.pitch_cmd if self.enable_pitch_cmd else 0.0
            upright, roll_deg, pitch_deg = self._is_upright(base_quat, target_pitch_rad=target_pitch)
            if not upright:
                return (
                    f"Excessive tilt (roll={roll_deg:.1f} deg, pitch={pitch_deg:.1f} deg, "
                    f"target_pitch={math.degrees(target_pitch):+.1f} deg)"
                )
        return None

    def _transition_state(self, new_state: DeployState, enter_mono: float, gc_was_enabled: bool) -> float:
        """ステート遷移を実行し，``RUNNING_POLICY`` 中の循環 GC 停止を抑止・復帰する．"""
        prev_state = self.state
        if gc_was_enabled:
            if prev_state != DeployState.RUNNING_POLICY and new_state == DeployState.RUNNING_POLICY:
                if gc.isenabled():
                    gc.disable()
            elif prev_state == DeployState.RUNNING_POLICY and new_state != DeployState.RUNNING_POLICY:
                if not gc.isenabled():
                    gc.enable()
        self.state = new_state
        if new_state != DeployState.RUNNING_POLICY:
            self._is_kneeling_latched = False
            self._curr_ref_dof_pos = self.default_dof_pos.copy()
        return enter_mono

    def run(self) -> int:
        """実機安全ステートマシン（ZERO_TORQUE <-> DEFAULT_POS <-> RUNNING_POLICY -> DAMPING_STOP）を実行する．"""
        print(
            f"G1 Sim2Real Deploy [{self.robot_model}] Ready: interface={self.interface}, "
            f"domain_id={self.domain_id}, scope={self.control_scope} (act={self.num_actions}/{self.num_dofs}), "
            f"height_cmd={self.enable_height_cmd}, device={self.device.type}, cpu_threads={torch.get_num_threads()}, "
            f"slots={len(self.dds_slots)}, inactive={self.inactive_slots}, "
            f"max_cmd=[-{self.min_vx:.2f}..+{self.max_cmd[0]:.2f}, ±{self.max_cmd[1]:.2f}, ±{self.max_cmd[2]:.2f}]"
        )
        gov_path = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
        try:
            if gov_path.exists() and gov_path.read_text(encoding="utf-8").strip() == "powersave":
                print(
                    "CAUTION: CPU scaling_governor is 'powersave'; AC power or 'performance' governor "
                    "is recommended for deterministic 50 Hz timing.",
                    file=sys.stderr,
                )
        except OSError:
            pass
        if self.dry_run_lo:
            print("DRY-RUN MODE ('lo' only): ZERO_TORQUE(0.6s) -> DEFAULT_POS -> RUNNING_POLICY -> DAMPING_STOP.")
        else:
            print(
                "State ZERO_TORQUE: [Start] Locked Stand, [A] Start Policy (upright), [B] Locked Stand, "
                "[Left/Right] Pelvis Pitch, [Up] Reset All Pose, [Select/L1+R1] E-Stop."
            )

        def _handle_signal(_sig: int, _frame: Any) -> None:
            self._stop_requested = True

        prev_sigint = signal.signal(signal.SIGINT, _handle_signal)
        prev_sigterm = signal.signal(signal.SIGTERM, _handle_signal)

        gc_was_enabled = gc.isenabled()
        if gc_was_enabled:
            gc.collect()
        start_mono = time.monotonic()
        prev_tick_mono = start_mono
        next_tick_mono = start_mono
        state_enter_mono = start_mono
        last_jitter_warn_mono = -1e9
        interp_start_q = self.dof_pos.copy()
        interp_duration = self.init_duration
        policy_steps = 0

        try:
            while not self._stop_requested:
                tick_start = time.monotonic()
                loop_dt = tick_start - prev_tick_mono if policy_steps > 0 or self.state != DeployState.ZERO_TORQUE else 0.0
                prev_tick_mono = tick_start

                self._poll_dds_state()
                now_state_mono = time.monotonic()

                base_quat = self.base_quat.copy()
                imu_rpy = self.imu_rpy.copy()
                local_ang_vel = self.local_ang_vel.copy()
                imu_acc = self.imu_acc.copy()
                dof_pos = self.dof_pos.copy()
                dof_vel = self.dof_vel.copy()
                dof_tau_est = self.dof_tau_est.copy()
                remote = self.remote_state
                low_tick = self.low_state_tick
                last_state_mono = self.last_low_state_mono
                sport_vel_world = self.sport_vel_world.copy()
                odom_vel_world = self.odom_vel_world.copy()
                sport_age = max(0.0, now_state_mono - self.sport_vel_mono) if self.sport_vel_mono > 0.0 else -1.0
                odom_age = max(0.0, now_state_mono - self.odom_vel_mono) if self.odom_vel_mono > 0.0 else -1.0
                sec_imu_quat = self.sec_imu_quat.copy()
                sec_imu_gyro = self.sec_imu_gyro.copy()
                sec_imu_age = max(0.0, now_state_mono - self.sec_imu_mono) if self.sec_imu_mono > 0.0 else -1.0
                local_lin_vel, lv_source_code = self._resolve_local_lin_vel(base_quat, now_state_mono)

                start_pressed = self.remote_parser.rising_edge(remote, "start")
                a_pressed = self.remote_parser.rising_edge(remote, "a")
                b_pressed = self.remote_parser.rising_edge(remote, "b")
                up_pressed = self.remote_parser.rising_edge(remote, "up")

                if self.state != DeployState.DAMPING_STOP and self.remote_parser.is_emergency_stop(remote):
                    print("Emergency stop button pressed on wireless remote -> transitioning to DAMPING_STOP.")
                    state_enter_mono = self._transition_state(DeployState.DAMPING_STOP, tick_start, gc_was_enabled)

                if self.state == DeployState.RUNNING_POLICY and b_pressed:
                    interp_start_q = dof_pos.copy()
                    interp_duration = min(1.0, self.init_duration)
                    self.height_goal = self.nominal_base_height
                    self.height_cmd = self.nominal_base_height
                    self.pitch_goal = 0.0
                    self.pitch_cmd = 0.0
                    self.arm_sdk_ext_pitch_active = False
                    self.arm_sdk_ext_pitch_goal = 0.0
                    self._arm_sdk_driving_pitch = False
                    self.arm_sdk_alpha = 0.0
                    state_enter_mono = self._transition_state(DeployState.DEFAULT_POS, tick_start, gc_was_enabled)
                    print("[B] pressed -> stopping policy and transitioning to DEFAULT_POS (Locked Stand).")

                safety_err = self.check_safety(base_quat, last_state_mono, now_state_mono)
                if safety_err is not None:
                    print(f"SAFETY INTERLOCK TRIGGERED: {safety_err} -> transitioning to DAMPING_STOP.")
                    state_enter_mono = self._transition_state(DeployState.DAMPING_STOP, tick_start, gc_was_enabled)

                tick_state = self.state
                cmd_vel_log = np.zeros(3, dtype=np.float64)
                cmd_height_log = float(self.height_cmd)
                cmd_pitch_log = float(self.pitch_cmd)
                target_q_log = dof_pos.copy()
                raw_action_log = np.zeros(self.num_actions, dtype=np.float64)
                infer_dt = 0.0
                stop_after_record = False

                if tick_state == DeployState.ZERO_TORQUE:
                    self._publish_cmd(self.pack_motor_cmd(None, None, None, active=False))
                    go_default = start_pressed or (self.dry_run_lo and (tick_start - state_enter_mono) >= 0.6)
                    if go_default:
                        interp_start_q = dof_pos.copy()
                        interp_duration = self.init_duration
                        self.height_goal = self.nominal_base_height
                        self.height_cmd = self.nominal_base_height
                        self.pitch_goal = 0.0
                        self.pitch_cmd = 0.0
                        self.arm_sdk_ext_pitch_active = False
                        self.arm_sdk_ext_pitch_goal = 0.0
                        self._arm_sdk_driving_pitch = False
                        self.arm_sdk_alpha = 0.0
                        state_enter_mono = self._transition_state(DeployState.DEFAULT_POS, tick_start, gc_was_enabled)
                        print("Transition -> DEFAULT_POS (interpolating smoothly to Locked Stand pose).")

                elif tick_state == DeployState.DEFAULT_POS:
                    ratio = min(1.0, (tick_start - state_enter_mono) / max(1e-3, interp_duration))
                    cmd_q = (1.0 - ratio) * interp_start_q + ratio * self.default_dof_pos
                    target_q_log = cmd_q.copy()
                    self._publish_cmd(self.pack_motor_cmd(cmd_q, self.kp, self.kd, active=True))

                    # 観測履歴を最新初期姿勢で常時同期
                    self.last_actions.fill(0.0)
                    self.gait_phase = 0.0
                    obs0 = self.build_single_obs(
                        np.zeros(3),
                        base_quat,
                        local_lin_vel,
                        local_ang_vel,
                        dof_pos,
                        dof_vel,
                        target_height=self.height_cmd,
                    )
                    for h in range(self.history_len):
                        self.obs_history[h, :] = obs0

                    go_policy = False
                    if ratio >= 1.0:
                        if a_pressed:
                            upright, roll_deg, pitch_deg = self._is_upright(base_quat)
                            if upright:
                                go_policy = True
                            else:
                                print(
                                    f"CAUTION: Ignored [A] because robot is not upright "
                                    f"(roll={roll_deg:.1f} deg, pitch={pitch_deg:.1f} deg > {self.max_tilt_deg:.1f} deg). "
                                    "Lift robot upright before starting policy."
                                )
                        elif self.dry_run_lo and (tick_start - state_enter_mono) >= (interp_duration + 0.5):
                            go_policy = True
                    if go_policy:
                        state_enter_mono = self._transition_state(DeployState.RUNNING_POLICY, tick_start, gc_was_enabled)
                        print("Transition -> RUNNING_POLICY (50 Hz neural policy active).")

                elif tick_state == DeployState.RUNNING_POLICY:
                    if self.dry_run_lo:
                        cmd_vel = self.dry_run_cmd.copy()
                        if self.dry_run_height is not None:
                            self.height_goal = min(self.height_max, max(self.height_min, self.dry_run_height))
                            max_h_delta = self.height_rate * self.control_dt
                            h_diff = self.height_goal - self.height_cmd
                            if abs(h_diff) <= max_h_delta:
                                self.height_cmd = self.height_goal
                            else:
                                self.height_cmd += max_h_delta if h_diff > 0.0 else -max_h_delta
                    else:
                        cmd_vel = self.remote_parser.to_velocity_command(remote, self.max_cmd, min_vx=self.min_vx)
                        self.height_goal, self.height_cmd = self.remote_parser.step_height_command(
                            remote,
                            self.height_goal,
                            self.height_cmd,
                            up_pressed=up_pressed,
                            nominal_height=self.nominal_base_height,
                            min_height=self.height_min,
                            max_height=self.height_max,
                            height_rate=self.height_rate,
                            dt=self.control_dt,
                        )
                        if up_pressed:
                            self.arm_sdk_ext_pitch_active = False
                            self.arm_sdk_ext_pitch_goal = 0.0
                            self._arm_sdk_driving_pitch = False
                            self.arm_sdk_target_weight = 0.0
                            self.arm_sdk_slot_active[:] = False
                    if self.enable_height_cmd and self.height_cmd < (self.walk_min_height - 1e-4):
                        cmd_vel[:] = 0.0

                    self.step_arm_sdk_state(now_state_mono, self.control_dt)
                    if self.enable_pitch_cmd:
                        min_deep = compute_g1_deep_min_pitch(
                            float(self.height_cmd),
                            enable_height_cmd=self.enable_height_cmd,
                            walk_min_height=self.walk_min_height,
                            height_min=self.height_min,
                            deep_min_pitch=self.deep_min_pitch,
                            kneel_enabled=self.kneel_enabled,
                            kneel_threshold_height=self.kneel_threshold_height,
                            kneel_pitch_blend_height=self.kneel_pitch_blend_height,
                            kneel_min_pitch_start=self.kneel_min_pitch_start,
                            kneel_min_pitch_end=self.kneel_min_pitch_end,
                        )
                        min_req_pitch = min_deep if min_deep > 1e-6 else self.pitch_min
                        if not self.dry_run_lo and not self._arm_sdk_driving_pitch:
                            self.pitch_goal, self.pitch_cmd = self.remote_parser.step_pitch_command(
                                remote,
                                self.pitch_goal,
                                self.pitch_cmd,
                                up_pressed=up_pressed,
                                min_req_pitch=min_req_pitch,
                                min_pitch=self.pitch_min,
                                max_pitch=self.pitch_max,
                                pitch_rate=self.pitch_rate,
                                dt=self.control_dt,
                            )
                        else:
                            eff_p_goal = float(np.clip(max(self.pitch_goal, min_req_pitch), self.pitch_min, self.pitch_max))
                            max_p_step = self.pitch_rate * self.control_dt
                            self.pitch_cmd = float(
                                np.clip(
                                    self.pitch_cmd + np.clip(eff_p_goal - self.pitch_cmd, -max_p_step, max_p_step),
                                    self.pitch_min,
                                    self.pitch_max,
                                )
                            )
                    cmd_vel_log = cmd_vel.copy()
                    cmd_height_log = float(self.height_cmd)
                    cmd_pitch_log = float(self.pitch_cmd)
                    single_obs = self.build_single_obs(
                        cmd_vel,
                        base_quat,
                        local_lin_vel,
                        local_ang_vel,
                        dof_pos,
                        dof_vel,
                        target_height=self.height_cmd,
                        target_pitch=self.pitch_cmd,
                    )
                    self.obs_history = np.roll(self.obs_history, shift=-1, axis=0)
                    self.obs_history[-1, :] = single_obs

                    t_inf0 = time.monotonic()
                    obs_tensor = torch.from_numpy(self.obs_history.reshape(1, -1)).to(
                        device=self.device, dtype=torch.float32
                    )
                    with torch.no_grad():
                        raw_action = self.policy(obs_tensor).squeeze(0).detach().cpu().numpy().astype(np.float64)
                    infer_dt = time.monotonic() - t_inf0

                    raw_action_log = raw_action.copy()
                    clipped_action = np.clip(raw_action, -10.0, 10.0)
                    self.last_actions = clipped_action
                    self._is_kneeling_latched = update_g1_kneel_latch(
                        self._is_kneeling_latched,
                        self.height_cmd,
                        enable_height_cmd=self.enable_height_cmd,
                        kneel_enabled=self.kneel_enabled,
                        kneel_threshold_height=self.kneel_threshold_height,
                        kneel_exit_hysteresis=self.kneel_exit_hysteresis,
                    )
                    target_ref = (
                        compute_g1_kneel_ref_dof_pos_np(
                            self.default_dof_pos,
                            self.joint_names,
                            self.height_cmd,
                            self.pitch_cmd,
                            kneel_side=self.kneel_side,
                            kneel_threshold_height=self.kneel_threshold_height,
                            height_min=self.height_min,
                            knee_height_offset=self.kneel_knee_height_offset,
                        )
                        if self._is_kneeling_latched
                        else self.default_dof_pos
                    )
                    self._curr_ref_dof_pos = step_kneel_ref_slew(
                        self._curr_ref_dof_pos,
                        target_ref,
                        self.kneel_ref_slew_rate,
                        self.control_dt,
                    )
                    target_q = self.default_dof_pos.copy()
                    act_idx = self.policy_action_indices
                    target_q[act_idx] = (
                        self._curr_ref_dof_pos[act_idx] + self.action_scales[act_idx] * clipped_action
                    )
                    target_q = np.clip(target_q, self.dof_lower, self.dof_upper)
                    target_q = self.apply_arm_sdk_upper_blend(target_q)
                    target_q_log = target_q.copy()
                    self.target_dof_pos = target_q
                    self._publish_cmd(self.pack_motor_cmd(target_q, self.kp, self.kd, active=True))

                    if float(np.linalg.norm(cmd_vel)) >= 1e-3 and not self._is_kneeling_latched:
                        phase_dt = (
                            min(max(loop_dt, 0.5 * self.control_dt), 2.5 * self.control_dt)
                            if policy_steps > 0
                            else self.control_dt
                        )
                        self.gait_phase = (
                            self.gait_phase + 2.0 * math.pi * self.gait_freq * phase_dt
                        ) % (2.0 * math.pi)
                    else:
                        self.gait_phase = 0.0
                    policy_steps += 1

                    if self.dry_run_lo and (tick_start - start_mono) >= self.dry_run_duration:
                        state_enter_mono = self._transition_state(DeployState.DAMPING_STOP, tick_start, gc_was_enabled)
                        print("Dry-run duration reached -> transitioning to DAMPING_STOP.")

                elif tick_state == DeployState.DAMPING_STOP:
                    zero_kp = np.zeros(self.num_dofs, dtype=np.float64)
                    self._publish_cmd(self.pack_motor_cmd(dof_pos, zero_kp, self.damping_kd, active=True))
                    if (tick_start - state_enter_mono) >= 0.4:
                        self._publish_cmd(self.pack_motor_cmd(None, None, None, active=False))
                        stop_after_record = True

                if self.recorder is not None and tick_state != DeployState.ZERO_TORQUE:
                    self.recorder.record(
                        wall_time=tick_start - start_mono,
                        loop_dt=loop_dt,
                        infer_dt=infer_dt,
                        lowstate_tick=low_tick,
                        lowstate_age_s=max(0.0, now_state_mono - last_state_mono),
                        sport_age_s=sport_age,
                        odom_age_s=odom_age,
                        secondary_imu_age_s=sec_imu_age,
                        lin_vel_source_used=lv_source_code,
                        deploy_state=tick_state.value,
                        imu_quat=base_quat,
                        imu_rpy=imu_rpy,
                        imu_gyro=local_ang_vel,
                        imu_acc=imu_acc,
                        secondary_imu_quat=sec_imu_quat,
                        secondary_imu_gyro=sec_imu_gyro,
                        projected_gravity=get_gravity_orientation_np(base_quat),
                        local_lin_vel=local_lin_vel,
                        sport_vel_world=sport_vel_world,
                        odom_vel_world=odom_vel_world,
                        cmd_vel=cmd_vel_log,
                        cmd_height=cmd_height_log,
                        cmd_pitch=cmd_pitch_log,
                        dof_pos=dof_pos,
                        dof_vel=dof_vel,
                        dof_tau_est=dof_tau_est,
                        target_dof_pos=target_q_log,
                        raw_actions=raw_action_log,
                    )

                if stop_after_record:
                    break

                if (
                    tick_state == DeployState.RUNNING_POLICY
                    and (infer_dt > 0.010 or loop_dt > (1.5 * self.control_dt))
                    and (tick_start - last_jitter_warn_mono) >= 2.0
                ):
                    print(
                        f"CAUTION: High timing jitter (loop_dt={loop_dt * 1e3:.2f} ms, infer_dt={infer_dt * 1e3:.2f} ms).",
                        file=sys.stderr,
                    )
                    last_jitter_warn_mono = tick_start

                next_tick_mono += self.control_dt
                now_after = time.monotonic()
                remain = next_tick_mono - now_after
                if remain > 0.0:
                    time.sleep(remain)
                elif -remain > self.control_dt:
                    next_tick_mono = now_after

            # Ctrl+C による脱出時も最後に必ず安全脱力コマンドを送信
            if self._stop_requested:
                self._publish_cmd(self.pack_motor_cmd(None, None, None, active=False))
        finally:
            if gc_was_enabled and not gc.isenabled():
                gc.enable()
            signal.signal(signal.SIGINT, prev_sigint)
            signal.signal(signal.SIGTERM, prev_sigterm)
            if self.recorder is not None and self.log_dir is not None:
                saved = self.recorder.save(self.log_dir)
                if saved is not None:
                    print(f"Telemetry saved to: {saved} ({len(self.recorder)} samples)")
            print(
                f"Deploy finished [{self.robot_model}]: final_state={self.state.name}, "
                f"policy_steps={policy_steps}, sent_lowcmd={self.sent_cmd_count}, rx_lowstate={self.low_state_count}"
            )
        return 0

    def close(self) -> None:
        """DDS パブリッシャ・ポーリングリーダを安全に終了・解放する．"""
        if self.low_cmd_pub is not None:
            try:
                self.low_cmd_pub.Close()
            except Exception:
                pass
        for poller in (
            self.low_state_poller,
            self.sport_poller,
            self.odom_poller,
            self.sec_imu_poller,
            self.arm_sdk_poller,
        ):
            if poller is not None:
                try:
                    poller.close()
                except Exception:
                    pass


def main() -> int:
    """Unitree G1 Sim2Real 実機制御エントリポイント．"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        choices=VALID_TASKS,
        default="walk",
        help="タスク種別（walk または walk_crouch，既定: walk）",
    )
    parser.add_argument("--interface", type=str, default=None, help="DDS ネットワークインタフェース名（例: enp3s0, eth0, lo）")
    parser.add_argument("--domain_id", type=int, default=0, help="CycloneDDS ドメイン ID（実機既定: 0，MuJoCo 検証例: 1）")
    parser.add_argument(
        "--robot_model",
        choices=VALID_G1_MODELS,
        default="g1_23dof",
        help="デプロイ対象の Unitree G1 モデル（g1_23dof または g1_29dof，既定: g1_23dof）",
    )
    parser.add_argument("-c", "--checkpoint", type=str, default=None, help="モデルチェックポイントパス")
    parser.add_argument("--robot_cfg", type=str, default=None, help="ロボット設定 YAML パス")
    parser.add_argument("--env_cfg", type=str, default=None, help="環境設定 YAML パス")
    parser.add_argument("--train_cfg", type=str, default=None, help="学習設定 YAML パス")
    parser.add_argument("--control_dt", type=float, default=0.02, help="ポリシー制御周期 [s]（既定: 0.02 = 50 Hz）")
    parser.add_argument("--init_duration", type=float, default=3.0, help="DEFAULT_POS 補間時間 [s]（既定: 3.0）")
    parser.add_argument("--kp_scale", type=float, default=1.0, help="実機 Kp 全体スケーリング係数（既定: 1.0）")
    parser.add_argument("--kd_scale", type=float, default=1.0, help="実機 Kd 全体スケーリング係数（既定: 1.0）")
    parser.add_argument("--action_scale_mult", type=float, default=1.0, help="行動スケール安全倍率（既定: 1.0）")
    parser.add_argument(
        "--max_cmd",
        nargs=3,
        type=float,
        default=None,
        help="スティック最大指令速度 [vx, vy, wz] 上限（省略時は env YAML 最大値かつ vx<=1.5 m/s）",
    )
    parser.add_argument("--height_rate", type=float, default=0.15, help="目標高さ変化レート [m/s]（既定: 0.15）")
    parser.add_argument("--max_tilt_deg", type=float, default=45.0, help="異常傾斜安全遮断角度 [deg]（既定: 45.0）")
    parser.add_argument(
        "--lin_vel_source",
        choices=("auto", "sportmode", "odom", "zero"),
        default="auto",
        help="Actor 観測の線形速度取得元（既定: auto）",
    )
    parser.add_argument("--skip_motion_switcher", action="store_true", help="MotionSwitcher モード解放をスキップ（非実機 DDS 検証用）")
    parser.add_argument(
        "--dry_run_lo",
        action="store_true",
        help="--interface lo 限定の自動状態遷移ドライランモード（実機 NIC 指定時は安全上エラー終了）",
    )
    parser.add_argument("--dry_run_duration", type=float, default=5.0, help="ドライラン時の終了継続時間 [s]（既定: 5.0）")
    parser.add_argument("--dry_run_cmd", nargs=3, type=float, default=[0.4, 0.0, 0.0], help="ドライラン時の固定速度コマンド")
    parser.add_argument("--dry_run_height", type=float, default=None, help="ドライラン時の目標ベース高さ [m]")
    parser.add_argument("--log_dir", type=str, default=None, help="テレメトリ保存先ディレクトリ（省略時は logs/deploy/<timestamp>）")
    parser.add_argument("--no_log", action="store_true", help="テレメトリ記録を無効化する")
    parser.add_argument("--analyze_log", type=str, default=None, help="保存済み telemetry.npz を診断解析して終了する")
    parser.add_argument("--device", type=str, default="cpu", help="推論デバイス（既定: cpu）")
    parser.add_argument(
        "--cpu_threads",
        type=int,
        default=1,
        help="CPU 推論時の PyTorch スレッド数（既定: 1．OpenMP 競合遅延防止用）",
    )
    args = parser.parse_args()

    project_root = Path(os.environ.get("PIXI_PROJECT_ROOT", Path(__file__).resolve().parent.parent))
    if args.analyze_log:
        return analyze_telemetry_log(_resolve_path(project_root, args.analyze_log))

    if not args.interface:
        parser.error("--interface is required unless --analyze_log is specified.")

    if args.checkpoint:
        ckpt_path = _resolve_path(project_root, args.checkpoint)
    elif args.task == "walk_crouch":
        model_ckpt = _resolve_path(project_root, f"logs/checkpoints/model_latest_{args.robot_model}_walk_crouch.pt")
        fallback_ckpt = _resolve_path(project_root, "logs/checkpoints/model_latest_walk_crouch.pt")
        ckpt_path = model_ckpt if model_ckpt.exists() else fallback_ckpt
    else:
        ckpt_path = _resolve_path(project_root, f"logs/checkpoints/model_latest_{args.robot_model}.pt")

    default_env = "config/env/g1_walk_crouch.yaml" if args.task == "walk_crouch" else "config/env/g1_walk.yaml"
    default_train = "config/train/g1_ppo_walk_crouch.yaml" if args.task == "walk_crouch" else "config/train/g1_ppo.yaml"
    robot_cfg_path = _resolve_path(project_root, args.robot_cfg or f"config/robot/unitree_{args.robot_model}.yaml")
    env_cfg_path = _resolve_path(project_root, args.env_cfg or default_env)
    train_cfg_path = _resolve_path(project_root, args.train_cfg or default_train)

    log_dir: Path | None = None
    if not args.no_log:
        if args.log_dir:
            log_dir = _resolve_path(project_root, args.log_dir)
        else:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_dir = project_root / "logs" / "deploy" / f"{args.robot_model}_{ts}"

    for req_path, label in (
        (ckpt_path, "Checkpoint"),
        (robot_cfg_path, "Robot config YAML"),
        (env_cfg_path, "Env config YAML"),
    ):
        if not req_path.exists():
            raise FileNotFoundError(f"{label} not found: {req_path}")

    deployer = G1RealDeployer(
        robot_model=args.robot_model,
        robot_cfg_path=robot_cfg_path,
        env_cfg_path=env_cfg_path,
        train_cfg_path=train_cfg_path,
        checkpoint_path=ckpt_path,
        interface=args.interface,
        domain_id=args.domain_id,
        device=args.device,
        cpu_threads=args.cpu_threads,
        control_dt=args.control_dt,
        init_duration=args.init_duration,
        kp_scale=args.kp_scale,
        kd_scale=args.kd_scale,
        action_scale_mult=args.action_scale_mult,
        max_cmd=tuple(args.max_cmd) if args.max_cmd is not None else None,
        max_tilt_deg=args.max_tilt_deg,
        lin_vel_source=args.lin_vel_source,
        skip_motion_switcher=args.skip_motion_switcher,
        dry_run_lo=args.dry_run_lo,
        dry_run_duration=args.dry_run_duration,
        dry_run_cmd=tuple(args.dry_run_cmd),
        height_rate=args.height_rate,
        dry_run_height=args.dry_run_height,
        log_dir=log_dir,
        project_root=project_root,
    )
    try:
        deployer.init_dds()
        return deployer.run()
    finally:
        deployer.close()


if __name__ == "__main__":
    raise SystemExit(main())
