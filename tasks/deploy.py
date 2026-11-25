#!/usr/bin/env python3
"""Unitree G1（23-DOF / 29-DOF）実機向け Sim2Real デプロイ（Unitree SDK2 Python / CycloneDDS）タスク．"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import Enum
import math
import os
from pathlib import Path
import signal
import struct
import threading
import time
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
import torch
import yaml

from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_ as HGLowCmdDefault
from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_ as HGLowCmd_, LowState_ as HGLowState_
from unitree_sdk2py.utils.crc import CRC

from gym_modules.sim2sim_policy import (
    _resolve_joint_param_array,
    get_gravity_orientation_np,
    load_actor_policy,
    quat_rotate_inverse_np,
    quat_to_rpy_np,
)

TOPIC_LOWCMD = "rt/lowcmd"
TOPIC_LOWSTATE = "rt/lowstate"
TOPIC_SPORTMODE = "rt/sportmodestate"
TOPIC_ODOMMODE = "rt/lf/odommodestate"

VALID_G1_MODELS = ("g1_23dof", "g1_29dof")
G1_NUM_MOTORS = 29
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
        """非常停止トリガ（B / Select / L1+R1 同時押し）を判定する．"""
        return bool(remote.b or remote.select or (remote.l1 and remote.r1))

    @staticmethod
    def to_velocity_command(remote: RemoteState, max_cmd: np.ndarray) -> np.ndarray:
        """左右スティック入力をボディ基準速度コマンド [vx, vy, wz] へ変換する．"""
        vx = float(remote.ly) * float(max_cmd[0])
        vy = -float(remote.lx) * float(max_cmd[1])
        wz = -float(remote.rx) * float(max_cmd[2])
        return np.array([vx, vy, wz], dtype=np.float64)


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
        control_dt: float = 0.02,
        init_duration: float = 3.0,
        kp_scale: float = 1.0,
        kd_scale: float = 1.0,
        action_scale_mult: float = 1.0,
        max_cmd: tuple[float, float, float] = (0.6, 0.3, 0.6),
        max_tilt_deg: float = 45.0,
        state_timeout_s: float = 0.25,
        lin_vel_source: str = "auto",
        skip_motion_switcher: bool = False,
        dry_run_lo: bool = False,
        dry_run_duration: float = 5.0,
        dry_run_cmd: tuple[float, float, float] = (0.4, 0.0, 0.0),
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
        self.max_cmd = np.asarray(max_cmd, dtype=np.float64)
        self.max_tilt_deg = float(max_tilt_deg)
        self.state_timeout_s = float(state_timeout_s)
        self.lin_vel_source = lin_vel_source
        self.skip_motion_switcher = bool(skip_motion_switcher)
        self.dry_run_lo = bool(dry_run_lo)
        self.dry_run_duration = float(dry_run_duration)
        self.dry_run_cmd = np.asarray(dry_run_cmd, dtype=np.float64)

        with robot_cfg_path.open(encoding="utf-8") as stream:
            self.robot_cfg: dict[str, Any] = yaml.safe_load(stream)
        with env_cfg_path.open(encoding="utf-8") as stream:
            self.env_cfg: dict[str, Any] = yaml.safe_load(stream)
        train_cfg: dict[str, Any] = {}
        if train_cfg_path is not None and train_cfg_path.exists():
            with train_cfg_path.open(encoding="utf-8") as stream:
                train_cfg = yaml.safe_load(stream) or {}

        self.joint_names: list[str] = list(self.robot_cfg["joint_names"])
        self.num_actions = len(self.joint_names)
        self.dds_slots = np.array([G1_CANONICAL_JOINT_SLOTS[name] for name in self.joint_names], dtype=np.int32)
        self.inactive_slots = sorted(set(range(G1_NUM_MOTORS)) - set(self.dds_slots.tolist()))

        self.history_len = int(self.env_cfg.get("history_len", 5))
        self.single_obs_dim = 16 + 3 * self.num_actions
        self.num_obs = self.single_obs_dim * self.history_len

        default_angles = self.robot_cfg.get("default_joint_angles", {})
        self.default_dof_pos = np.array(
            [float(default_angles.get(name, 0.0)) for name in self.joint_names],
            dtype=np.float64,
        )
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
        self.policy, obs_dim, act_dim = load_actor_policy(checkpoint_path, train_cfg=train_cfg, device=self.device)
        if obs_dim != self.num_obs or act_dim != self.num_actions:
            raise ValueError(
                f"Checkpoint dims ({obs_dim} -> {act_dim}) mismatch {self.robot_model} ({self.num_obs} -> {self.num_actions})."
            )

        self.crc = CRC()
        self.remote_parser = WirelessRemoteParser()
        self._lock = threading.Lock()
        self._stop_requested = False

        self.low_state_count = 0
        self.last_low_state_mono = 0.0
        self.mode_machine = 0
        self.base_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.local_ang_vel = np.zeros(3, dtype=np.float64)
        self.dof_pos = self.default_dof_pos.copy()
        self.dof_vel = np.zeros(self.num_actions, dtype=np.float64)
        self.remote_state = RemoteState()

        self.sport_vel_world = np.zeros(3, dtype=np.float64)
        self.sport_vel_mono = 0.0
        self.odom_vel_world = np.zeros(3, dtype=np.float64)
        self.odom_vel_mono = 0.0
        self._warned_zero_lin_vel = False

        self.state = DeployState.ZERO_TORQUE
        self.last_actions = np.zeros(self.num_actions, dtype=np.float64)
        self.target_dof_pos = self.default_dof_pos.copy()
        self.gait_phase = 0.0
        self.obs_history = np.zeros((self.history_len, self.single_obs_dim), dtype=np.float32)

        self.low_cmd = HGLowCmdDefault()
        self.low_cmd_pub: ChannelPublisher | None = None
        self.low_state_sub: ChannelSubscriber | None = None
        self.sport_sub: ChannelSubscriber | None = None
        self.odom_sub: ChannelSubscriber | None = None
        self.sent_cmd_count = 0

    def _on_low_state(self, msg: HGLowState_) -> None:
        with self._lock:
            self.low_state_count += 1
            self.last_low_state_mono = time.monotonic()
            self.mode_machine = int(msg.mode_machine)
            self.base_quat = np.array([float(msg.imu_state.quaternion[k]) for k in range(4)], dtype=np.float64)
            self.local_ang_vel = np.array([float(msg.imu_state.gyroscope[k]) for k in range(3)], dtype=np.float64)
            for idx, slot in enumerate(self.dds_slots):
                ms = msg.motor_state[int(slot)]
                self.dof_pos[idx] = float(ms.q)
                self.dof_vel[idx] = float(ms.dq)
            self.remote_state = self.remote_parser.parse(msg.wireless_remote)

    def _on_sport_state(self, msg: SportModeState_) -> None:
        with self._lock:
            self.sport_vel_world = np.array([float(msg.velocity[k]) for k in range(3)], dtype=np.float64)
            self.sport_vel_mono = time.monotonic()

    def _on_odom_state(self, msg: SportModeState_) -> None:
        with self._lock:
            self.odom_vel_world = np.array([float(msg.velocity[k]) for k in range(3)], dtype=np.float64)
            self.odom_vel_mono = time.monotonic()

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
        """CycloneDDS チャネルを初期化し `rt/lowstate` ハンドシェイクを待機する．"""
        ChannelFactoryInitialize(self.domain_id, self.interface)
        self.release_high_level_mode()

        self.low_cmd_pub = ChannelPublisher(TOPIC_LOWCMD, HGLowCmd_)
        self.low_cmd_pub.Init()

        self.low_state_sub = ChannelSubscriber(TOPIC_LOWSTATE, HGLowState_)
        self.low_state_sub.Init(self._on_low_state, 10)

        self.sport_sub = ChannelSubscriber(TOPIC_SPORTMODE, SportModeState_)
        self.sport_sub.Init(self._on_sport_state, 10)

        self.odom_sub = ChannelSubscriber(TOPIC_ODOMMODE, SportModeState_)
        self.odom_sub.Init(self._on_odom_state, 10)

        wait_start = time.monotonic()
        while time.monotonic() - wait_start < 5.0:
            with self._lock:
                if self.low_state_count > 0:
                    return
            time.sleep(0.02)
        raise RuntimeError(
            f"Timed out waiting for '{TOPIC_LOWSTATE}' on interface='{self.interface}', domain_id={self.domain_id}."
        )

    def _resolve_local_lin_vel(self, base_quat: np.ndarray, now_mono: float) -> np.ndarray:
        """設定と受信鮮度に基づきベース局所線形速度 [vx, vy, vz] を返す．"""
        fresh_limit = 0.15
        if self.lin_vel_source == "zero":
            return np.zeros(3, dtype=np.float64)
        if self.lin_vel_source in ("auto", "sportmode") and (now_mono - self.sport_vel_mono) <= fresh_limit:
            return quat_rotate_inverse_np(base_quat, self.sport_vel_world)
        if self.lin_vel_source in ("auto", "odom") and (now_mono - self.odom_vel_mono) <= fresh_limit:
            return quat_rotate_inverse_np(base_quat, self.odom_vel_world)
        if not self._warned_zero_lin_vel:
            print(
                f"WARNING: No fresh velocity on '{TOPIC_SPORTMODE}'/'{TOPIC_ODOMMODE}'; using zero lin_vel fallback.",
            )
            self._warned_zero_lin_vel = True
        return np.zeros(3, dtype=np.float64)

    def build_single_obs(
        self,
        command: np.ndarray,
        base_quat: np.ndarray,
        local_lin_vel: np.ndarray,
        local_ang_vel: np.ndarray,
        dof_pos: np.ndarray,
        dof_vel: np.ndarray,
    ) -> np.ndarray:
        """実機センサ値から 1 フレーム Actor 観測ベクトル（16 + 3 * num_actions 次元）を構築する．"""
        projected_gravity = get_gravity_orientation_np(base_quat)
        cmd = np.asarray(command, dtype=np.float64).reshape(3)
        if float(np.linalg.norm(cmd)) < 1e-3:
            clock = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64)
        else:
            clock = np.array(
                [
                    math.sin(self.gait_phase),
                    math.cos(self.gait_phase),
                    math.sin(self.gait_phase + math.pi),
                    math.cos(self.gait_phase + math.pi),
                ],
                dtype=np.float64,
            )

        return np.concatenate(
            [
                cmd * self.cmd_scale,
                projected_gravity,
                local_ang_vel * self.ang_vel_scale,
                local_lin_vel * self.lin_vel_scale,
                (dof_pos - self.default_dof_pos) * self.dof_pos_scale,
                dof_vel * self.dof_vel_scale,
                self.last_actions,
                clock,
            ]
        ).astype(np.float32)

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
            if not active:
                mc.mode = 0
                mc.q = 0.0
                mc.dq = 0.0
                mc.tau = 0.0
                mc.kp = 0.0
                mc.kd = 0.0
            else:
                mc.mode = 1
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

    def check_safety(self, base_quat: np.ndarray, last_state_mono: float, now_mono: float) -> str | None:
        """姿勢角超過および受信途絶ウォッチドッグの異常理由を返す（正常時は ``None``）．"""
        if self.state in (DeployState.DEFAULT_POS, DeployState.RUNNING_POLICY):
            if (now_mono - last_state_mono) > self.state_timeout_s:
                return f"LowState timeout ({now_mono - last_state_mono:.3f}s > {self.state_timeout_s:.3f}s)"
            rpy_deg = np.abs(quat_to_rpy_np(base_quat) * (180.0 / math.pi))
            if float(rpy_deg[0]) > self.max_tilt_deg or float(rpy_deg[1]) > self.max_tilt_deg:
                return f"Excessive tilt (roll={rpy_deg[0]:.1f} deg, pitch={rpy_deg[1]:.1f} deg)"
        return None

    def run(self) -> int:
        """実機安全ステートマシン（ZERO_TORQUE -> DEFAULT_POS -> RUNNING_POLICY -> DAMPING_STOP）を実行する．"""
        print(
            f"G1 Sim2Real Deploy [{self.robot_model}] Ready: interface={self.interface}, "
            f"domain_id={self.domain_id}, slots={len(self.dds_slots)}, inactive={self.inactive_slots}"
        )
        if self.dry_run_lo:
            print("DRY-RUN MODE ('lo' only): ZERO_TORQUE(0.6s) -> DEFAULT_POS -> RUNNING_POLICY -> DAMPING_STOP.")
        else:
            print("State ZERO_TORQUE: Press [Start] to move to default stance, then [A] to start policy, [B/Select] to stop.")

        def _handle_signal(_sig: int, _frame: Any) -> None:
            self._stop_requested = True

        prev_sigint = signal.signal(signal.SIGINT, _handle_signal)
        prev_sigterm = signal.signal(signal.SIGTERM, _handle_signal)

        start_mono = time.monotonic()
        state_enter_mono = start_mono
        interp_start_q = self.dof_pos.copy()
        policy_steps = 0

        try:
            while not self._stop_requested:
                tick_start = time.monotonic()
                with self._lock:
                    base_quat = self.base_quat.copy()
                    local_ang_vel = self.local_ang_vel.copy()
                    dof_pos = self.dof_pos.copy()
                    dof_vel = self.dof_vel.copy()
                    remote = self.remote_state
                    last_state_mono = self.last_low_state_mono
                    local_lin_vel = self._resolve_local_lin_vel(base_quat, tick_start)

                if self.remote_parser.is_emergency_stop(remote):
                    print("Emergency stop button pressed on wireless remote -> transitioning to DAMPING_STOP.")
                    self.state = DeployState.DAMPING_STOP
                    state_enter_mono = tick_start

                safety_err = self.check_safety(base_quat, last_state_mono, tick_start)
                if safety_err is not None:
                    print(f"SAFETY INTERLOCK TRIGGERED: {safety_err} -> transitioning to DAMPING_STOP.")
                    self.state = DeployState.DAMPING_STOP
                    state_enter_mono = tick_start

                if self.state == DeployState.ZERO_TORQUE:
                    self._publish_cmd(self.pack_motor_cmd(None, None, None, active=False))
                    go_default = self.remote_parser.rising_edge(remote, "start") or (
                        self.dry_run_lo and (tick_start - state_enter_mono) >= 0.6
                    )
                    if go_default:
                        interp_start_q = dof_pos.copy()
                        self.state = DeployState.DEFAULT_POS
                        state_enter_mono = tick_start
                        print("Transition -> DEFAULT_POS (interpolating smoothly to standing pose).")

                elif self.state == DeployState.DEFAULT_POS:
                    ratio = min(1.0, (tick_start - state_enter_mono) / self.init_duration)
                    cmd_q = (1.0 - ratio) * interp_start_q + ratio * self.default_dof_pos
                    self._publish_cmd(self.pack_motor_cmd(cmd_q, self.kp, self.kd, active=True))

                    # 観測履歴を最新初期姿勢で常時同期
                    self.last_actions.fill(0.0)
                    self.gait_phase = 0.0
                    obs0 = self.build_single_obs(
                        np.zeros(3), base_quat, local_lin_vel, local_ang_vel, dof_pos, dof_vel
                    )
                    for h in range(self.history_len):
                        self.obs_history[h, :] = obs0

                    go_policy = (ratio >= 1.0) and (
                        self.remote_parser.rising_edge(remote, "a")
                        or (self.dry_run_lo and (tick_start - state_enter_mono) >= (self.init_duration + 0.5))
                    )
                    if go_policy:
                        self.state = DeployState.RUNNING_POLICY
                        state_enter_mono = tick_start
                        print("Transition -> RUNNING_POLICY (50 Hz neural policy active).")

                elif self.state == DeployState.RUNNING_POLICY:
                    cmd_vel = (
                        self.dry_run_cmd.copy()
                        if self.dry_run_lo
                        else self.remote_parser.to_velocity_command(remote, self.max_cmd)
                    )
                    single_obs = self.build_single_obs(
                        cmd_vel, base_quat, local_lin_vel, local_ang_vel, dof_pos, dof_vel
                    )
                    self.obs_history = np.roll(self.obs_history, shift=-1, axis=0)
                    self.obs_history[-1, :] = single_obs

                    obs_tensor = torch.from_numpy(self.obs_history.reshape(1, -1)).to(
                        device=self.device, dtype=torch.float32
                    )
                    with torch.no_grad():
                        raw_action = self.policy(obs_tensor).squeeze(0).detach().cpu().numpy().astype(np.float64)

                    clipped_action = np.clip(raw_action, -10.0, 10.0)
                    self.last_actions = clipped_action
                    target_q = np.clip(
                        self.default_dof_pos + self.action_scales * clipped_action,
                        self.dof_lower,
                        self.dof_upper,
                    )
                    self.target_dof_pos = target_q
                    self._publish_cmd(self.pack_motor_cmd(target_q, self.kp, self.kd, active=True))

                    if float(np.linalg.norm(cmd_vel)) >= 1e-3:
                        self.gait_phase = (
                            self.gait_phase + 2.0 * math.pi * self.gait_freq * self.control_dt
                        ) % (2.0 * math.pi)
                    else:
                        self.gait_phase = 0.0
                    policy_steps += 1

                    if self.dry_run_lo and (tick_start - start_mono) >= self.dry_run_duration:
                        self.state = DeployState.DAMPING_STOP
                        state_enter_mono = tick_start
                        print("Dry-run duration reached -> transitioning to DAMPING_STOP.")

                elif self.state == DeployState.DAMPING_STOP:
                    zero_kp = np.zeros(self.num_actions, dtype=np.float64)
                    self._publish_cmd(self.pack_motor_cmd(dof_pos, zero_kp, self.damping_kd, active=True))
                    if (tick_start - state_enter_mono) >= 0.4:
                        self._publish_cmd(self.pack_motor_cmd(None, None, None, active=False))
                        break

                remain = self.control_dt - (time.monotonic() - tick_start)
                if remain > 0.0:
                    time.sleep(remain)

            # Ctrl+C による脱出時も最後に必ず安全脱力コマンドを送信
            if self._stop_requested:
                self._publish_cmd(self.pack_motor_cmd(None, None, None, active=False))
        finally:
            signal.signal(signal.SIGINT, prev_sigint)
            signal.signal(signal.SIGTERM, prev_sigterm)
            print(
                f"Deploy finished [{self.robot_model}]: final_state={self.state.name}, "
                f"policy_steps={policy_steps}, sent_lowcmd={self.sent_cmd_count}, rx_lowstate={self.low_state_count}"
            )
        return 0

    def close(self) -> None:
        """DDS パブリッシャ・サブスクライバを安全に終了・解放する．"""
        for ch in (self.low_cmd_pub, self.low_state_sub, self.sport_sub, self.odom_sub):
            if ch is not None:
                try:
                    ch.Close()
                except Exception:
                    pass


def main() -> int:
    """Unitree G1 Sim2Real 実機制御エントリポイント．"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", type=str, required=True, help="DDS ネットワークインタフェース名（例: enp3s0, eth0, lo）")
    parser.add_argument("--domain_id", type=int, default=0, help="CycloneDDS ドメイン ID（実機既定: 0，MuJoCo 検証例: 1）")
    parser.add_argument(
        "--robot_model",
        choices=VALID_G1_MODELS,
        default="g1_23dof",
        help="デプロイ対象の Unitree G1 モデル（g1_23dof または g1_29dof，既定: g1_23dof）",
    )
    parser.add_argument("-c", "--checkpoint", type=str, default=None, help="モデルチェックポイントパス")
    parser.add_argument("--robot_cfg", type=str, default=None, help="ロボット設定 YAML パス")
    parser.add_argument("--env_cfg", type=str, default="config/env/g1_walk.yaml", help="環境設定 YAML パス")
    parser.add_argument("--train_cfg", type=str, default="config/train/g1_ppo.yaml", help="学習設定 YAML パス")
    parser.add_argument("--control_dt", type=float, default=0.02, help="ポリシー制御周期 [s]（既定: 0.02 = 50 Hz）")
    parser.add_argument("--init_duration", type=float, default=3.0, help="DEFAULT_POS 補間時間 [s]（既定: 3.0）")
    parser.add_argument("--kp_scale", type=float, default=1.0, help="実機 Kp 全体スケーリング係数（既定: 1.0）")
    parser.add_argument("--kd_scale", type=float, default=1.0, help="実機 Kd 全体スケーリング係数（既定: 1.0）")
    parser.add_argument("--action_scale_mult", type=float, default=1.0, help="行動スケール安全倍率（既定: 1.0）")
    parser.add_argument(
        "--max_cmd",
        nargs=3,
        type=float,
        default=[0.6, 0.3, 0.6],
        help="スティック最大指令速度 [vx, vy, wz] 上限（既定: 0.6 0.3 0.6）",
    )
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
    parser.add_argument("--device", type=str, default="cpu", help="推論デバイス（既定: cpu）")
    args = parser.parse_args()

    project_root = Path(os.environ.get("PIXI_PROJECT_ROOT", Path(__file__).resolve().parent.parent))
    ckpt_path = _resolve_path(project_root, args.checkpoint or f"logs/checkpoints/model_latest_{args.robot_model}.pt")
    robot_cfg_path = _resolve_path(project_root, args.robot_cfg or f"config/robot/unitree_{args.robot_model}.yaml")
    env_cfg_path = _resolve_path(project_root, args.env_cfg)
    train_cfg_path = _resolve_path(project_root, args.train_cfg)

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
        control_dt=args.control_dt,
        init_duration=args.init_duration,
        kp_scale=args.kp_scale,
        kd_scale=args.kd_scale,
        action_scale_mult=args.action_scale_mult,
        max_cmd=tuple(args.max_cmd),
        max_tilt_deg=args.max_tilt_deg,
        lin_vel_source=args.lin_vel_source,
        skip_motion_switcher=args.skip_motion_switcher,
        dry_run_lo=args.dry_run_lo,
        dry_run_duration=args.dry_run_duration,
        dry_run_cmd=tuple(args.dry_run_cmd),
        project_root=project_root,
    )
    try:
        deployer.init_dds()
        return deployer.run()
    finally:
        deployer.close()


if __name__ == "__main__":
    raise SystemExit(main())
