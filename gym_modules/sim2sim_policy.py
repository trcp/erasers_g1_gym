"""Unitree G1（23-DOF / 29-DOF）強化学習ポリシーの MuJoCo Sim2Sim 推論・観測・テレオペ制御モジュール．"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
import torch.nn as nn
import yaml

_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "elu": nn.ELU,
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "leaky_relu": nn.LeakyReLU,
    "lrelu": nn.LeakyReLU,
    "silu": nn.SiLU,
    "swish": nn.SiLU,
}


def quat_rotate_inverse_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """ワールド座標系ベクトル v をクォータニオン q=[w, x, y, z] でボディ局所座標系へ変換する．"""
    w = float(q[0])
    xyz = np.asarray(q[1:4], dtype=np.float64)
    vec = np.asarray(v, dtype=np.float64)
    a = vec * (2.0 * w * w - 1.0)
    b = np.cross(xyz, vec) * (2.0 * w)
    c = xyz * (2.0 * float(np.dot(xyz, vec)))
    return a - b + c


def get_gravity_orientation_np(q: np.ndarray) -> np.ndarray:
    """ワールド重力ベクトル [0, 0, -1] をベース局所フレームへ射影する．"""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    gx = -2.0 * (x * z - w * y)
    gy = -2.0 * (y * z + w * x)
    gz = -(1.0 - 2.0 * (x * x + y * y))
    return np.array([gx, gy, gz], dtype=np.float64)


# Unitree G1 片膝立ち参照計算用の実機機構定数（g1_23dof / g1_29dof 共通 [m]）
_G1_HIP_Z_REL: float = -0.10270
_G1_THIGH_LEN: float = 0.33660
_G1_SHIN_LEN: float = 0.30001
_G1_SOLE_Z_OFF: float = 0.05256
_G1_KNEEL_LEG_JOINTS: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)


def compute_g1_deep_min_pitch(
    target_height: float,
    *,
    enable_height_cmd: bool,
    walk_min_height: float,
    height_min: float,
    deep_min_pitch: float,
    kneel_enabled: bool = False,
    kneel_threshold_height: float = 0.35,
    kneel_pitch_blend_height: float = 0.32,
    kneel_min_pitch_start: float = 0.26,
    kneel_min_pitch_end: float = 0.14,
) -> float:
    """深しゃがみ域および片膝立ち域で要求される区分線形最小前傾ピッチ角 [rad] を返す．"""
    if not (enable_height_cmd and walk_min_height > height_min + 1e-4):
        return 0.0
    h = float(target_height)
    if kneel_enabled and kneel_threshold_height > height_min + 1e-4:
        if h >= kneel_threshold_height:
            span = max(1e-3, walk_min_height - kneel_threshold_height)
            alpha = min(1.0, max(0.0, (walk_min_height - h) / span))
            return float(deep_min_pitch) * alpha
        blend_h = min(kneel_threshold_height - 1e-3, float(kneel_pitch_blend_height))
        if h >= blend_h:
            span = max(1e-3, kneel_threshold_height - blend_h)
            alpha = min(1.0, max(0.0, (kneel_threshold_height - h) / span))
            return float(deep_min_pitch) + (float(kneel_min_pitch_start) - float(deep_min_pitch)) * alpha
        low_span = max(1e-3, blend_h - height_min)
        alpha = min(1.0, max(0.0, (blend_h - h) / low_span))
        return float(kneel_min_pitch_start) + (float(kneel_min_pitch_end) - float(kneel_min_pitch_start)) * alpha

    deep_alpha = min(1.0, max(0.0, (walk_min_height - h) / max(1e-3, walk_min_height - height_min)))
    return float(deep_min_pitch) * deep_alpha


def update_g1_kneel_latch(
    prev_latched: bool,
    target_height: float,
    *,
    enable_height_cmd: bool,
    kneel_enabled: bool,
    kneel_threshold_height: float,
    kneel_exit_hysteresis: float = 0.02,
) -> bool:
    """片膝立ち突入／離脱ヒステリシス状態を更新する．"""
    if not (enable_height_cmd and kneel_enabled):
        return False
    h = float(target_height)
    if h < float(kneel_threshold_height):
        return True
    if prev_latched and h < (float(kneel_threshold_height) + max(0.0, float(kneel_exit_hysteresis))):
        return True
    return False


def compute_g1_gait_clock(
    command: np.ndarray,
    gait_phase: float,
    *,
    is_kneeling: bool = False,
    kneel_side: float = 1.0,
) -> np.ndarray:
    """歩行・静止・片膝立ち共通の 4 次元クロック観測ベクトル [sin_l, cos_l, sin_r, cos_r] を返す．"""
    if is_kneeling:
        cos_l = 1.0 if kneel_side >= 0.0 else -1.0
        return np.array([0.0, cos_l, 0.0, -cos_l], dtype=np.float64)
    cmd = np.asarray(command, dtype=np.float64).reshape(3)
    if float(np.linalg.norm(cmd)) < 1e-3:
        return np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64)
    return np.array(
        [
            math.sin(gait_phase),
            math.cos(gait_phase),
            math.sin(gait_phase + math.pi),
            math.cos(gait_phase + math.pi),
        ],
        dtype=np.float64,
    )


def step_kneel_ref_slew(
    curr_ref: np.ndarray,
    target_ref: np.ndarray,
    slew_rate: float,
    dt: float,
) -> np.ndarray:
    """片膝立ち遷移時の基準関節参照角を最大変化率 slew_rate [rad/s] で滑らかに補間する．"""
    if slew_rate <= 0.0:
        return np.array(target_ref, dtype=np.float64, copy=True)
    max_step = float(slew_rate) * max(0.0, float(dt))
    delta = np.clip(target_ref - curr_ref, -max_step, max_step)
    return curr_ref + delta


def compute_g1_kneel_ref_dof_pos_np(
    default_dof_pos: np.ndarray,
    joint_names: list[str] | tuple[str, ...],
    target_height: float,
    target_pitch: float,
    *,
    kneel_side: float = 1.0,
    kneel_threshold_height: float = 0.35,
    height_min: float = 0.27,
    knee_height_offset: float = 0.066,
) -> np.ndarray:
    """学習環境 `_solve_g1_kneel_leg_angles` と等価な NumPy 版片膝立ち参照関節角 [num_dofs] を返す．"""
    ref = np.array(default_dof_pos, dtype=np.float64, copy=True)
    name_to_idx = {name: idx for idx, name in enumerate(joint_names)}
    if not all(j in name_to_idx for j in _G1_KNEEL_LEG_JOINTS):
        return ref

    side = 1.0 if kneel_side >= 0.0 else -1.0
    span = max(1e-3, float(kneel_threshold_height) - float(height_min))
    alpha = min(1.0, max(0.0, (float(kneel_threshold_height) - float(target_height)) / span))
    theta_p = min(0.58, max(0.12, float(target_pitch)))
    sin_tp, cos_tp = math.sin(theta_p), math.cos(theta_p)
    x_hip = _G1_HIP_Z_REL * sin_tp
    z_hip = float(target_height) + _G1_HIP_Z_REL * cos_tp

    dx_f = 0.185 + 0.015 * alpha
    dy_f_shift = -0.038 * side
    dx_rel = dx_f - x_hip
    dz_rel = _G1_SOLE_Z_OFF - z_hip

    bf = math.atan2(dy_f_shift, max(0.12, math.hypot(dx_rel, dz_rel)))
    dz_rot = dz_rel / max(0.70, math.cos(bf))
    r_max = _G1_THIGH_LEN + _G1_SHIN_LEN - 5.0e-3
    r_min = abs(_G1_THIGH_LEN - _G1_SHIN_LEN) + 5.0e-3
    r = min(r_max, max(r_min, math.hypot(dx_rel, dz_rot)))
    r2 = r * r

    alpha_leg = math.atan2(-dx_rel, -dz_rot)
    cos_b1 = min(1.0, max(-1.0, (_G1_THIGH_LEN**2 + r2 - _G1_SHIN_LEN**2) / (2.0 * _G1_THIGH_LEN * r)))
    b1 = math.acos(cos_b1)
    cos_kn = min(1.0, max(-1.0, (_G1_THIGH_LEN**2 + _G1_SHIN_LEN**2 - r2) / (2.0 * _G1_THIGH_LEN * _G1_SHIN_LEN)))
    kn_f = math.pi - math.acos(cos_kn)
    phi1_f = alpha_leg - b1
    phi2_f = phi1_f + kn_f

    c_bf, s_bf = math.cos(bf), math.sin(bf)
    c_p1, s_p1 = math.cos(phi1_f), math.sin(phi1_f)
    c0_2, c2_2 = s_p1, c_bf * c_p1
    r02 = cos_tp * c0_2 - sin_tp * c2_2
    r12 = -s_bf * c_p1
    r22 = sin_tp * c0_2 + cos_tp * c2_2
    hr_f = math.asin(min(0.999, max(-0.999, -r12)))
    hp_f = math.atan2(r02, r22)
    hy_f = math.atan2(s_bf * s_p1, c_bf)
    ap_f = -phi2_f
    ar_f = -bf

    dy_r_shift = 0.02 * side
    br = math.asin(min(0.5, max(-0.5, dy_r_shift / _G1_THIGH_LEN)))
    c_br, s_br = math.cos(br), math.sin(br)
    cos_phi1_r = min(0.999, max(-0.999, -(float(knee_height_offset) - z_hip) / (_G1_THIGH_LEN * c_br)))
    phi1_r = math.acos(cos_phi1_r)
    c_pr, s_pr = math.cos(phi1_r), math.sin(phi1_r)
    cr0_2, cr2_2 = s_pr, c_br * c_pr
    rr02 = cos_tp * cr0_2 - sin_tp * cr2_2
    rr12 = -s_br * c_pr
    rr22 = sin_tp * cr0_2 + cos_tp * cr2_2
    hr_r = math.asin(min(0.999, max(-0.999, -rr12)))
    hp_r = math.atan2(rr02, rr22)
    hy_r = math.atan2(s_br * s_pr, c_br)
    phi_shin_r = 1.76
    kn_r = min(2.60, max(0.35, phi_shin_r - phi1_r))
    phi_shin_eff = phi1_r + kn_r
    z_ap_r = float(knee_height_offset) - 0.30001 * math.cos(phi_shin_eff)
    rhs_toe = min(0.999, max(-0.999, (z_ap_r - 0.005) / 0.12908))
    # 閉形式 Root 1（底屈側つま先接地：膝・足先同時接地かつ足首中立 ap_r ≈ -0.138 rad）
    ap_raw = (math.pi - math.asin(rhs_toe)) - 0.3773 - phi_shin_eff
    ap_r = min(0.45, max(-0.80, math.atan2(math.sin(ap_raw), math.cos(ap_raw))))
    ar_r = 0.0

    front = (hp_f, hr_f, hy_f, kn_f, ap_f, ar_f)
    rear = (hp_r, hr_r, hy_r, kn_r, ap_r, ar_r)
    left_vals, right_vals = (front, rear) if side >= 0.0 else (rear, front)
    for jname, val in zip(_G1_KNEEL_LEG_JOINTS[:6], left_vals):
        ref[name_to_idx[jname]] = val
    for jname, val in zip(_G1_KNEEL_LEG_JOINTS[6:], right_vals):
        ref[name_to_idx[jname]] = val
    return ref


def quat_to_rpy_np(q: np.ndarray) -> np.ndarray:
    """クォータニオン [w, x, y, z] をロール・ピッチ・ヨー角 [rad] に変換する．"""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    r32 = 2.0 * (y * z + w * x)
    r33 = 1.0 - 2.0 * (x * x + y * y)
    r31 = max(-0.999999, min(0.999999, 2.0 * (x * z - w * y)))
    r21 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (y * y + z * z)
    return np.array([math.atan2(r32, r33), math.asin(-r31), math.atan2(r21, r11)], dtype=np.float64)


def _resolve_joint_param_array(
    joint_names: list[str],
    param_spec: dict[str, Any] | float | int,
    default_val: float,
) -> np.ndarray:
    """部位名部分一致（長いキー優先）またはスカラー値から関節別 1D 配列を構築する．"""
    if not isinstance(param_spec, dict):
        return np.full((len(joint_names),), float(param_spec), dtype=np.float64)

    sorted_items = sorted(param_spec.items(), key=lambda kv: len(kv[0]), reverse=True)
    values: list[float] = []
    for name in joint_names:
        matched = float(default_val)
        for key, val in sorted_items:
            if key in name:
                matched = float(val)
                break
        values.append(matched)
    return np.asarray(values, dtype=np.float64)


class _NormalizedActorPolicy(nn.Module):
    """rsl_rl EmpiricalNormalization + MLPModel と出力一致する軽量推論ラッパ．"""

    def __init__(
        self,
        mlp: nn.Sequential,
        mean: torch.Tensor | None,
        std: torch.Tensor | None,
        eps: float = 1e-2,
    ) -> None:
        super().__init__()
        self.mlp = mlp
        self.eps = eps
        if mean is not None and std is not None:
            self.register_buffer("obs_mean", mean.clone().detach())
            self.register_buffer("obs_std", std.clone().detach())
            self.has_norm = True
        else:
            self.has_norm = False

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if self.has_norm:
            obs = (obs - self.obs_mean) / (self.obs_std + self.eps)
        return self.mlp(obs)


def load_actor_policy(
    checkpoint_path: str | Path,
    train_cfg: dict[str, Any] | None = None,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, int, int]:
    """学習済みチェックポイントから rsl_rl 非依存の PyTorch Actor 推論モデルを復元する．"""
    ckpt = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Unsupported checkpoint format: {checkpoint_path}")

    act_name = str((train_cfg or {}).get("actor", {}).get("activation", "elu")).lower()
    act_cls = _ACTIVATIONS.get(act_name, nn.ELU)

    if isinstance(ckpt.get("actor_state_dict"), dict):
        sd = ckpt["actor_state_dict"]
        prefix = "mlp."
        mean = sd.get("obs_normalizer._mean")
        std = sd.get("obs_normalizer._std")
    elif isinstance(ckpt.get("model_state_dict"), dict):
        sd = ckpt["model_state_dict"]
        prefix = "actor." if any(k.startswith("actor.") for k in sd) else "actor_mlp."
        mean = sd.get("actor_obs_normalizer._mean")
        std = sd.get("actor_obs_normalizer._std")
    else:
        raise KeyError(f"Neither 'actor_state_dict' nor 'model_state_dict' found in {checkpoint_path}")

    layer_indices = sorted(
        {
            int(k[len(prefix) :].split(".", 1)[0])
            for k in sd
            if k.startswith(prefix) and k.endswith(".weight")
        }
    )
    if not layer_indices:
        raise KeyError(f"No linear weights with prefix '{prefix}' found in {checkpoint_path}")

    modules: list[nn.Module] = []
    loaded_sd: dict[str, torch.Tensor] = {}
    in_dim = int(sd[f"{prefix}{layer_indices[0]}.weight"].shape[1])
    out_dim = int(sd[f"{prefix}{layer_indices[-1]}.weight"].shape[0])

    for i, src_idx in enumerate(layer_indices):
        w = sd[f"{prefix}{src_idx}.weight"]
        b = sd[f"{prefix}{src_idx}.bias"]
        lin = nn.Linear(int(w.shape[1]), int(w.shape[0]), bias=True)
        seq_idx = len(modules)
        modules.append(lin)
        loaded_sd[f"{seq_idx}.weight"] = w
        loaded_sd[f"{seq_idx}.bias"] = b
        if i < len(layer_indices) - 1:
            modules.append(act_cls())

    mlp = nn.Sequential(*modules).to(device)
    mlp.load_state_dict(loaded_sd)

    norm_mean = mean.to(device=device, dtype=torch.float32) if isinstance(mean, torch.Tensor) else None
    norm_std = std.to(device=device, dtype=torch.float32) if isinstance(std, torch.Tensor) else None
    policy = _NormalizedActorPolicy(mlp=mlp, mean=norm_mean, std=norm_std, eps=1e-2).to(device)
    policy.eval()
    return policy, in_dim, out_dim


class G1Sim2SimController:
    """``config/robot/unitree_g1_<23dof|29dof>.yaml`` と ``config/env/g1_walk*.yaml`` に準拠した Sim2Sim 制御器．"""

    def __init__(
        self,
        robot_cfg_path: str | Path,
        env_cfg_path: str | Path,
    ) -> None:
        with Path(robot_cfg_path).open(encoding="utf-8") as stream:
            self.robot_cfg: dict[str, Any] = yaml.safe_load(stream)
        with Path(env_cfg_path).open(encoding="utf-8") as stream:
            self.env_cfg: dict[str, Any] = yaml.safe_load(stream)

        self.joint_names: list[str] = list(self.robot_cfg["joint_names"])
        self.num_dofs = len(self.joint_names)
        self.control_scope = str(self.env_cfg.get("control_scope", "full_body")).strip().lower()
        if self.control_scope not in ("full_body", "lower_body"):
            raise ValueError(f"Unsupported control_scope '{self.control_scope}' in env config.")
        self.leg_indices: list[int] = [
            idx for idx, name in enumerate(self.joint_names) if any(k in name for k in ("hip_", "knee", "ankle_"))
        ]
        self.arm_indices: list[int] = [idx for idx in range(self.num_dofs) if idx not in self.leg_indices]
        self.action_indices = np.asarray(
            self.leg_indices if self.control_scope == "lower_body" else list(range(self.num_dofs)),
            dtype=np.int32,
        )
        self.num_actions = int(len(self.action_indices))

        self.history_len = int(self.env_cfg.get("history_len", 5))
        obs_cfg = self.env_cfg.get("obs", {})
        self.include_actor_lin_vel = bool(obs_cfg.get("include_actor_lin_vel", False))
        self.include_upper_body_obs = (
            bool(obs_cfg.get("include_upper_body_obs", False))
            and self.control_scope == "lower_body"
            and len(self.arm_indices) > 0
        )
        height_cfg = self.env_cfg.get("height_commands", {})
        self.enable_height_cmd = bool(height_cfg.get("enabled", False))
        pitch_cfg = self.env_cfg.get("pitch_commands", {})
        self.enable_pitch_cmd = bool(pitch_cfg.get("enabled", False))
        gait_cfg = self.env_cfg.get("gait", {})
        self.nominal_base_height = float(gait_cfg.get("nominal_base_height", 0.78))
        h_range = height_cfg.get("base_height", [0.55, 0.78])
        self.height_range = (float(h_range[0]), float(h_range[1]))
        self.walk_min_height = float(height_cfg.get("walk_min_height", self.height_range[0]))
        self.kneel_enabled = bool(height_cfg.get("kneel_enabled", False))
        self.kneel_threshold_height = float(height_cfg.get("kneel_threshold_height", min(self.walk_min_height, 0.35)))
        self.kneel_exit_hysteresis = float(height_cfg.get("kneel_exit_hysteresis", 0.02))
        self.kneel_knee_height_offset = float(height_cfg.get("kneel_knee_height_offset", 0.066))
        self.kneel_ref_slew_rate = float(height_cfg.get("kneel_ref_slew_rate", 2.5))
        self.kneel_side: float = 1.0
        self._is_kneeling_latched: bool = False
        self.target_height = self.nominal_base_height
        p_range = pitch_cfg.get("pelvis_pitch", [-0.25, 0.61])
        self.pitch_range: tuple[float, float] = (float(p_range[0]), float(p_range[1]))
        self.deep_min_pitch = float(pitch_cfg.get("deep_min_pitch", 0.55))
        self.kneel_pitch_blend_height = float(
            pitch_cfg.get("kneel_pitch_blend_height", max(self.height_range[0], self.kneel_threshold_height - 0.03))
        )
        self.kneel_min_pitch_start = float(pitch_cfg.get("kneel_min_pitch_start", 0.26))
        self.kneel_min_pitch_end = float(pitch_cfg.get("kneel_min_pitch_end", 0.14))
        self.target_pitch = 0.0

        self.single_obs_dim = 0
        self.num_obs = 0
        self.obs_history = np.zeros((1, 1), dtype=np.float32)
        self._recompute_obs_dims()

        self.spawn_pos = np.asarray(self.robot_cfg.get("spawn_pos", [0.0, 0.0, 0.793]), dtype=np.float64)
        self.spawn_quat = np.asarray(self.robot_cfg.get("spawn_quat", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64)

        default_angles = self.robot_cfg.get("default_joint_angles", {})
        self.default_dof_pos = np.array(
            [float(default_angles.get(name, 0.0)) for name in self.joint_names],
            dtype=np.float64,
        )

        self.kp = _resolve_joint_param_array(
            self.joint_names,
            self.robot_cfg.get("joint_kp", {}),
            float(self.robot_cfg.get("default_kp", 100.0)),
        )
        self.kd = _resolve_joint_param_array(
            self.joint_names,
            self.robot_cfg.get("joint_kd", {}),
            float(self.robot_cfg.get("default_kd", 2.0)),
        )
        self.effort_limit = _resolve_joint_param_array(
            self.joint_names,
            self.robot_cfg.get("joint_effort_limit", {}),
            float(self.robot_cfg.get("default_effort_limit", 88.0)),
        )
        self.action_scales = _resolve_joint_param_array(
            self.joint_names,
            self.robot_cfg.get("joint_action_scales", {}),
            float(self.robot_cfg.get("default_action_scale", 0.22)),
        )

        obs_scales = self.env_cfg.get("obs_scales", {})
        self.cmd_scale = float(obs_scales.get("commands", 1.0))
        self.lin_vel_scale = float(obs_scales.get("lin_vel", 2.0))
        self.ang_vel_scale = float(obs_scales.get("ang_vel", 0.25))
        self.dof_pos_scale = float(obs_scales.get("dof_pos", 1.0))
        self.dof_vel_scale = float(obs_scales.get("dof_vel", 0.05))

        period = float(gait_cfg.get("period", 0.6))
        self.gait_freq = float(gait_cfg.get("frequency", 1.0 / max(1e-6, period)))

        # MuJoCo モデルとの名前解決バッファ（物理関節数 num_dofs 基準）
        self._qpos_adr = np.zeros(self.num_dofs, dtype=np.int32)
        self._dof_adr = np.zeros(self.num_dofs, dtype=np.int32)
        self._act_id = np.zeros(self.num_dofs, dtype=np.int32)
        self._dof_lower = np.full(self.num_dofs, -math.pi, dtype=np.float64)
        self._dof_upper = np.full(self.num_dofs, math.pi, dtype=np.float64)
        self._sensor_adr: dict[str, int] = {}

        # 状態バッファ
        self.last_actions = np.zeros(self.num_actions, dtype=np.float64)
        self.target_dof_pos = self.default_dof_pos.copy()
        self._curr_ref_dof_pos = self.default_dof_pos.copy()
        self.gait_phase = 0.0

    def _recompute_obs_dims(self) -> None:
        """現在の制御対象・高さ/ピッチ指令・線形速度・上半身観測設定に応じて観測次元と履歴バッファを再構築する．"""
        cmd_dim = 3 + (1 if self.enable_height_cmd else 0) + (1 if self.enable_pitch_cmd else 0)
        lv_dim = 3 if self.include_actor_lin_vel else 0
        upper_dim = len(self.arm_indices) if (self.include_upper_body_obs and self.control_scope == "lower_body") else 0
        self.single_obs_dim = cmd_dim + 6 + lv_dim + 3 * self.num_actions + upper_dim + 4
        self.num_obs = self.single_obs_dim * self.history_len
        self.obs_history = np.zeros((self.history_len, self.single_obs_dim), dtype=np.float32)

    def compute_deep_min_pitch(self, target_height: float) -> float:
        """深しゃがみ域・片膝立ち域で要求される最小前傾ピッチ [rad] を返す．"""
        return compute_g1_deep_min_pitch(
            target_height,
            enable_height_cmd=self.enable_height_cmd,
            walk_min_height=self.walk_min_height,
            height_min=self.height_range[0],
            deep_min_pitch=self.deep_min_pitch,
            kneel_enabled=self.kneel_enabled,
            kneel_threshold_height=self.kneel_threshold_height,
            kneel_pitch_blend_height=self.kneel_pitch_blend_height,
            kneel_min_pitch_start=self.kneel_min_pitch_start,
            kneel_min_pitch_end=self.kneel_min_pitch_end,
        )

    def configure_for_policy_dims(self, in_dim: int, out_dim: int | None = None) -> None:
        """チェックポイント入出力次元に応じて制御対象（full/lower）・上半身観測・高さ/ピッチ指令有無・線形速度有無を自動整合する．"""
        if out_dim is not None:
            if out_dim == len(self.leg_indices):
                self.control_scope = "lower_body"
                self.action_indices = np.asarray(self.leg_indices, dtype=np.int32)
            elif out_dim == self.num_dofs:
                self.control_scope = "full_body"
                self.action_indices = np.arange(self.num_dofs, dtype=np.int32)
            else:
                raise ValueError(
                    f"Checkpoint action_dim ({out_dim}) does not match full_body ({self.num_dofs}) "
                    f"or lower_body ({len(self.leg_indices)})."
                )
            self.num_actions = int(len(self.action_indices))
            self.last_actions = np.zeros(self.num_actions, dtype=np.float64)

        if in_dim % self.history_len != 0:
            raise ValueError(
                f"Checkpoint obs_dim ({in_dim}) is not divisible by history_len={self.history_len}."
            )
        single_dim = in_dim // self.history_len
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
                f"Checkpoint obs_dim ({in_dim}) does not match {self.num_actions}-action "
                f"history_len={self.history_len} expected dims ({expected})."
            )
        self._recompute_obs_dims()

    def configure_for_policy_in_dim(self, in_dim: int) -> None:
        """チェックポイント入力次元に応じて Actor の観測構成を自動整合する（後方互換ラッパ）．"""
        self.configure_for_policy_dims(in_dim, None)

    def bind_mujoco_model(self, mj_model: mujoco.MjModel) -> None:
        """設定 YAML に定義された実関節およびセンサを MuJoCo モデル上の ID へ名前解決する．"""
        joint_to_act: dict[int, int] = {}
        for a_id in range(mj_model.nu):
            if int(mj_model.actuator_trntype[a_id]) == int(mujoco.mjtTrn.mjTRN_JOINT):
                j_id = int(mj_model.actuator_trnid[a_id, 0])
                joint_to_act[j_id] = a_id

        for idx, jname in enumerate(self.joint_names):
            j_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if j_id < 0:
                raise RuntimeError(f"Joint '{jname}' not found in MuJoCo model.")
            if j_id not in joint_to_act:
                raise RuntimeError(f"No actuator bound to joint '{jname}' in MuJoCo model.")
            self._qpos_adr[idx] = int(mj_model.jnt_qposadr[j_id])
            self._dof_adr[idx] = int(mj_model.jnt_dofadr[j_id])
            self._act_id[idx] = int(joint_to_act[j_id])
            if bool(mj_model.jnt_limited[j_id]):
                self._dof_lower[idx] = float(mj_model.jnt_range[j_id, 0])
                self._dof_upper[idx] = float(mj_model.jnt_range[j_id, 1])

        self._sensor_adr.clear()
        for sname in ("imu_quat", "imu_gyro", "frame_pos", "frame_vel"):
            sid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, sname)
            if sid >= 0:
                self._sensor_adr[sname] = int(mj_model.sensor_adr[sid])

    def reset_state(
        self,
        mj_model: mujoco.MjModel,
        mj_data: mujoco.MjData,
        command: np.ndarray,
        target_height: float | None = None,
        target_pitch: float | None = None,
    ) -> None:
        """G1 を初期スポーン位置・立位関節角に配置し，観測履歴バッファを同期する．"""
        mj_data.qpos[:] = 0.0
        mj_data.qvel[:] = 0.0
        mj_data.ctrl[:] = 0.0
        mj_data.qpos[0:3] = self.spawn_pos
        mj_data.qpos[3:7] = self.spawn_quat
        mj_data.qpos[self._qpos_adr] = self.default_dof_pos
        mujoco.mj_forward(mj_model, mj_data)

        self.last_actions.fill(0.0)
        self.target_dof_pos[:] = self.default_dof_pos
        self._curr_ref_dof_pos = self.default_dof_pos.copy()
        self.gait_phase = 0.0
        self._is_kneeling_latched = False
        self.kneel_side = 1.0
        self.target_height = self.nominal_base_height if target_height is None else float(target_height)
        self.target_pitch = 0.0 if target_pitch is None else float(target_pitch)
        single_obs = self.compute_single_obs(
            mj_data,
            command,
            target_height=self.target_height,
            target_pitch=self.target_pitch,
        )
        for h in range(self.history_len):
            self.obs_history[h, :] = single_obs

    def read_base_state(self, mj_data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """現在のベース位置・クォータニオン・局所線形速度・局所角速度を返す．"""
        sdata = mj_data.sensordata
        if "frame_pos" in self._sensor_adr:
            p_adr = self._sensor_adr["frame_pos"]
            base_pos = np.asarray(sdata[p_adr : p_adr + 3], dtype=np.float64)
        else:
            base_pos = np.asarray(mj_data.qpos[0:3], dtype=np.float64)

        if "imu_quat" in self._sensor_adr:
            q_adr = self._sensor_adr["imu_quat"]
            base_quat = np.asarray(sdata[q_adr : q_adr + 4], dtype=np.float64)
        else:
            base_quat = np.asarray(mj_data.qpos[3:7], dtype=np.float64)

        if "frame_vel" in self._sensor_adr:
            v_adr = self._sensor_adr["frame_vel"]
            world_lin_vel = np.asarray(sdata[v_adr : v_adr + 3], dtype=np.float64)
        else:
            world_lin_vel = np.asarray(mj_data.qvel[0:3], dtype=np.float64)

        if "imu_gyro" in self._sensor_adr:
            g_adr = self._sensor_adr["imu_gyro"]
            local_ang_vel = np.asarray(sdata[g_adr : g_adr + 3], dtype=np.float64)
        else:
            local_ang_vel = np.asarray(mj_data.qvel[3:6], dtype=np.float64)

        local_lin_vel = quat_rotate_inverse_np(base_quat, world_lin_vel)
        return base_pos, base_quat, local_lin_vel, local_ang_vel

    def compute_single_obs(
        self,
        mj_data: mujoco.MjData,
        command: np.ndarray,
        target_height: float | None = None,
        target_pitch: float | None = None,
    ) -> np.ndarray:
        """現在の 1 フレーム分 Actor 観測ベクトルを計算する．"""
        _, base_quat, local_lin_vel, local_ang_vel = self.read_base_state(mj_data)
        projected_gravity = get_gravity_orientation_np(base_quat)

        act_idx = self.action_indices
        all_dof_pos = np.asarray(mj_data.qpos[self._qpos_adr], dtype=np.float64)
        dof_pos = all_dof_pos[act_idx]
        dof_vel = np.asarray(mj_data.qvel[self._dof_adr], dtype=np.float64)[act_idx]
        default_act = self.default_dof_pos[act_idx]

        cmd = np.asarray(command, dtype=np.float64).reshape(3)
        h_val = self.target_height if target_height is None else float(target_height)
        p_val = self.target_pitch if target_pitch is None else float(target_pitch)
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
                (dof_pos - default_act) * self.dof_pos_scale,
                dof_vel * self.dof_vel_scale,
                self.last_actions,
            ]
        )
        if self.include_upper_body_obs and len(self.arm_indices) > 0:
            arm_idx = np.asarray(self.arm_indices, dtype=np.intp)
            parts.append((all_dof_pos[arm_idx] - self.default_dof_pos[arm_idx]) * self.dof_pos_scale)
        parts.append(clock)
        single_obs = np.concatenate(parts)
        return single_obs.astype(np.float32)

    def infer_action(
        self,
        policy: nn.Module,
        device: torch.device,
        command: np.ndarray,
        control_dt: float,
        target_height: float | None = None,
        target_pitch: float | None = None,
    ) -> np.ndarray:
        """現在の観測履歴からポリシー推論を行い目標関節角と歩行位相を更新する．"""
        if target_height is not None:
            self.target_height = float(target_height)
        if target_pitch is not None:
            self.target_pitch = float(target_pitch)
        self._is_kneeling_latched = update_g1_kneel_latch(
            self._is_kneeling_latched,
            self.target_height,
            enable_height_cmd=self.enable_height_cmd,
            kneel_enabled=self.kneel_enabled,
            kneel_threshold_height=self.kneel_threshold_height,
            kneel_exit_hysteresis=self.kneel_exit_hysteresis,
        )
        obs_flat = torch.from_numpy(self.obs_history.reshape(1, -1)).to(device=device, dtype=torch.float32)
        with torch.no_grad():
            raw_action = policy(obs_flat).squeeze(0).detach().cpu().numpy().astype(np.float64)

        clipped_action = np.clip(raw_action, -10.0, 10.0)
        self.last_actions = clipped_action
        target_ref = (
            compute_g1_kneel_ref_dof_pos_np(
                self.default_dof_pos,
                self.joint_names,
                self.target_height,
                self.target_pitch,
                kneel_side=self.kneel_side,
                kneel_threshold_height=self.kneel_threshold_height,
                height_min=self.height_range[0],
                knee_height_offset=self.kneel_knee_height_offset,
            )
            if self._is_kneeling_latched
            else self.default_dof_pos
        )
        self._curr_ref_dof_pos = step_kneel_ref_slew(
            self._curr_ref_dof_pos,
            target_ref,
            self.kneel_ref_slew_rate,
            control_dt,
        )
        target = self.default_dof_pos.copy()
        act_idx = self.action_indices
        target[act_idx] = self._curr_ref_dof_pos[act_idx] + self.action_scales[act_idx] * clipped_action
        self.target_dof_pos = np.clip(target, self._dof_lower, self._dof_upper)

        cmd_norm = float(np.linalg.norm(np.asarray(command, dtype=np.float64).reshape(3)))
        if cmd_norm >= 1e-3 and not self._is_kneeling_latched:
            self.gait_phase = (self.gait_phase + 2.0 * math.pi * self.gait_freq * control_dt) % (2.0 * math.pi)
        else:
            self.gait_phase = 0.0
        return self.target_dof_pos

    def push_next_observation(
        self,
        mj_data: mujoco.MjData,
        command: np.ndarray,
        target_height: float | None = None,
        target_pitch: float | None = None,
    ) -> None:
        """次ステップ用の単フレーム観測を履歴バッファ末尾へプッシュする．"""
        single_obs = self.compute_single_obs(
            mj_data,
            command,
            target_height=target_height,
            target_pitch=target_pitch,
        )
        self.obs_history = np.roll(self.obs_history, shift=-1, axis=0)
        self.obs_history[-1, :] = single_obs

    def apply_pd_control(self, mj_data: mujoco.MjData) -> None:
        """実関節に PD 制御トルクを印加し，ダミー関節アクチュエータは 0 維持する．"""
        q = np.asarray(mj_data.qpos[self._qpos_adr], dtype=np.float64)
        dq = np.asarray(mj_data.qvel[self._dof_adr], dtype=np.float64)
        tau = self.kp * (self.target_dof_pos - q) - self.kd * dq
        tau = np.clip(tau, -self.effort_limit, self.effort_limit)
        mj_data.ctrl[:] = 0.0
        mj_data.ctrl[self._act_id] = tau


class ElasticBand:
    """転倒防止・立位制御デバッグ用の仮想バネ・ダンパ支持機構．"""

    def __init__(
        self,
        anchor: tuple[float, float, float] = (0.0, 0.0, 2.2),
        length: float = 0.80,
        stiffness: float = 650.0,
        damping: float = 65.0,
        enable: bool = True,
    ) -> None:
        self.point = np.array(anchor, dtype=np.float64)
        self.length = float(length)
        self.stiffness = float(stiffness)
        self.damping = float(damping)
        self.enable = bool(enable)

    def advance(self, pos: np.ndarray, vel: np.ndarray) -> np.ndarray:
        """現在位置・速度に対する 3 次元支持力 [N] を計算する．"""
        delta = self.point - np.asarray(pos, dtype=np.float64)
        distance = float(np.linalg.norm(delta))
        if distance < 1e-6:
            return np.zeros(3, dtype=np.float64)
        direction = delta / distance
        vel_proj = float(np.dot(np.asarray(vel, dtype=np.float64), direction))
        force_mag = self.stiffness * (distance - self.length) - self.damping * vel_proj
        return force_mag * direction

    def apply_to_data(self, mj_data: mujoco.MjData, body_id: int) -> None:
        """有効時は支持力を印加し，無効時は残留外力をゼロクリアする．"""
        if body_id <= 0:
            return
        if self.enable:
            mj_data.xfrc_applied[body_id, :3] = self.advance(
                mj_data.xpos[body_id],
                mj_data.cvel[body_id, 3:6],
            )
        else:
            mj_data.xfrc_applied[body_id, :3] = 0.0

    def key_callback(self, key: int) -> None:
        """MuJoCo/GLFW キー操作（7/8/9）で吊り下げ長と有効状態を制御する．"""
        try:
            glfw = mujoco.glfw.glfw
        except Exception:
            return
        if key in (glfw.KEY_7, glfw.KEY_KP_7):
            self.length = max(0.1, self.length - 0.1)
        elif key in (glfw.KEY_8, glfw.KEY_KP_8):
            self.length += 0.1
        elif key in (glfw.KEY_9, glfw.KEY_KP_9):
            self.enable = not self.enable


def resolve_band_body_id(mj_model: mujoco.MjModel) -> int:
    """仮想吊り下げ力を印加する胴体ボディ ID を解決する．"""
    for bname in ("torso_link", "pelvis", "base_link"):
        bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, bname)
        if bid > 0:
            return int(bid)
    return 1


@dataclass
class TeleopCommandState:
    """``--teleop`` キーボード操作の状態機械．

    既定では ``policy_active=False``（待機）で開始し，``P`` キー押下で初めて起動する．
    """

    fwd_speed: float = 0.60
    bwd_speed: float = 0.40
    lat_speed: float = 0.30
    yaw_speed: float = 0.60
    min_speed: float = 0.10
    min_fwd_speed: float | None = None
    min_bwd_speed: float | None = None
    min_lat_speed: float | None = None
    min_yaw_speed: float | None = None
    max_fwd_speed: float = 1.00
    max_bwd_speed: float = 0.60
    max_lat_speed: float = 0.40
    max_yaw_speed: float = 0.80
    adjust_rate: float = 0.50  # [unit / s]
    height_min: float = 0.55
    height_max: float = 0.78
    walk_min_height: float = 0.55
    nominal_height: float = 0.78
    height_rate: float = 0.15  # [m / s]
    target_height_goal: float | None = None
    target_height: float | None = None
    enable_height_cmd: bool = True
    enable_pitch_cmd: bool = False
    pitch_min: float = -0.25
    pitch_max: float = 0.61
    deep_min_pitch: float = 0.55
    kneel_enabled: bool = False
    kneel_threshold_height: float = 0.35
    kneel_pitch_blend_height: float = 0.32
    kneel_min_pitch_start: float = 0.26
    kneel_min_pitch_end: float = 0.14
    pitch_rate: float = 0.50
    target_pitch_goal: float = 0.0
    target_pitch: float = 0.0
    policy_active: bool = False
    emergency_stop: bool = False

    def __post_init__(self) -> None:
        if self.min_fwd_speed is None:
            self.min_fwd_speed = self.min_speed
        if self.min_bwd_speed is None:
            self.min_bwd_speed = self.min_speed
        if self.min_lat_speed is None:
            self.min_lat_speed = self.min_speed
        if self.min_yaw_speed is None:
            self.min_yaw_speed = self.min_speed
        self.fwd_speed = min(self.max_fwd_speed, max(self.min_fwd_speed, self.fwd_speed))
        self.bwd_speed = min(self.max_bwd_speed, max(self.min_bwd_speed, self.bwd_speed))
        self.lat_speed = min(self.max_lat_speed, max(self.min_lat_speed, self.lat_speed))
        self.yaw_speed = min(self.max_yaw_speed, max(self.min_yaw_speed, self.yaw_speed))
        self.height_min = float(self.height_min)
        self.height_max = max(self.height_min, float(self.height_max))
        self.walk_min_height = min(self.height_max, max(self.height_min, float(self.walk_min_height)))
        if self.target_height_goal is None:
            self.target_height_goal = self.nominal_height
        self.target_height_goal = min(self.height_max, max(self.height_min, float(self.target_height_goal)))
        if self.target_height is None:
            self.target_height = self.target_height_goal
        self.target_height = min(self.height_max, max(self.height_min, float(self.target_height)))
        self.pitch_min = float(self.pitch_min)
        self.pitch_max = max(self.pitch_min, float(self.pitch_max))
        self.pitch_rate = max(1e-3, float(self.pitch_rate))
        self.target_pitch_goal = min(self.pitch_max, max(self.pitch_min, float(self.target_pitch_goal)))
        self.target_pitch = min(self.pitch_max, max(self.pitch_min, float(self.target_pitch)))

    @classmethod
    def from_env_cfg(
        cls,
        env_cfg: dict[str, Any],
        *,
        policy_active: bool = False,
        emergency_stop: bool = False,
        initial_height: float | None = None,
        height_rate: float = 0.15,
    ) -> TeleopCommandState:
        """``--env_cfg`` で読み込んだ環境設定辞書の ``commands`` / ``height_commands`` / ``pitch_commands`` から上下限を構築する．"""
        cmd_cfg = env_cfg.get("commands", {})
        lin_x = cmd_cfg.get("lin_vel_x", [-0.6, 1.0])
        lin_y = cmd_cfg.get("lin_vel_y", [-0.4, 0.4])
        ang_yaw = cmd_cfg.get("ang_vel_yaw", [-0.8, 0.8])

        max_fwd = max(0.0, float(lin_x[1]))
        max_bwd = max(0.0, -float(lin_x[0]))
        max_lat = max(abs(float(lin_y[0])), abs(float(lin_y[1])))
        max_yaw = max(abs(float(ang_yaw[0])), abs(float(ang_yaw[1])))

        db_x = float(cmd_cfg.get("deadband_lin_vel_x", 0.10))
        db_y = float(cmd_cfg.get("deadband_lin_vel_y", 0.08))
        db_w = float(cmd_cfg.get("deadband_ang_vel_yaw", 0.08))

        gait_cfg = env_cfg.get("gait", {})
        nom_h = float(gait_cfg.get("nominal_base_height", 0.78))
        height_cfg = env_cfg.get("height_commands", {})
        h_range = height_cfg.get("base_height", [0.55, 0.78])
        h_min, h_max = float(h_range[0]), float(h_range[1])
        walk_min_h = float(height_cfg.get("walk_min_height", h_min))
        init_h = nom_h if initial_height is None else min(h_max, max(h_min, float(initial_height)))
        pitch_cfg = env_cfg.get("pitch_commands", {})
        p_range = pitch_cfg.get("pelvis_pitch", [-0.25, 0.61])

        return cls(
            min_fwd_speed=min(max_fwd, max(0.0, db_x)),
            min_bwd_speed=min(max_bwd, max(0.0, db_x)),
            min_lat_speed=min(max_lat, max(0.0, db_y)),
            min_yaw_speed=min(max_yaw, max(0.0, db_w)),
            max_fwd_speed=max_fwd,
            max_bwd_speed=max_bwd,
            max_lat_speed=max_lat,
            max_yaw_speed=max_yaw,
            height_min=h_min,
            height_max=h_max,
            walk_min_height=walk_min_h,
            nominal_height=nom_h,
            height_rate=float(height_rate),
            target_height_goal=init_h,
            target_height=init_h,
            enable_height_cmd=bool(height_cfg.get("enabled", False)),
            enable_pitch_cmd=bool(pitch_cfg.get("enabled", False)),
            pitch_min=float(p_range[0]),
            pitch_max=float(p_range[1]),
            deep_min_pitch=float(pitch_cfg.get("deep_min_pitch", 0.55)),
            kneel_enabled=bool(height_cfg.get("kneel_enabled", False)),
            kneel_threshold_height=float(height_cfg.get("kneel_threshold_height", min(walk_min_h, 0.35))),
            kneel_pitch_blend_height=float(pitch_cfg.get("kneel_pitch_blend_height", max(h_min, 0.32))),
            kneel_min_pitch_start=float(pitch_cfg.get("kneel_min_pitch_start", 0.26)),
            kneel_min_pitch_end=float(pitch_cfg.get("kneel_min_pitch_end", 0.14)),
            policy_active=policy_active,
            emergency_stop=emergency_stop,
        )

    def toggle_policy(self) -> bool:
        """ポリシー起動 / 一時停止状態を切り替える．"""
        self.policy_active = not self.policy_active
        return self.policy_active

    def trigger_emergency_stop(self) -> None:
        """緊急停止（タスクキル要求）フラグを立てる．"""
        self.emergency_stop = True
        self.policy_active = False

    def reset_height(self) -> None:
        """目標高さゴールのみを立位基準高さへ戻し，次ステップ以降の補間で滑らかに復帰させる．"""
        self.target_height_goal = min(self.height_max, max(self.height_min, self.nominal_height))

    def reset_pitch(self) -> None:
        """目標骨盤ピッチゴールを垂直（0 rad）へ戻す．"""
        self.target_pitch_goal = 0.0

    def reset_pose(self) -> None:
        """高さ・骨盤ピッチの全姿勢目標を初期ノミナル姿勢へ一括リセットする．"""
        self.reset_height()
        self.reset_pitch()

    def update(self, pressed_keys: set[str], dt: float) -> np.ndarray:
        """現在押し続けられているキー集合から速度・高さ・ピッチ更新と目標コマンド [vx, vy, wz] を返す．"""
        keys = {k.lower() for k in pressed_keys}
        dt_pos = max(0.0, float(dt))
        speed_delta = 0.0
        if "r" in keys and "f" not in keys:
            speed_delta = self.adjust_rate * dt_pos
        elif "f" in keys and "r" not in keys:
            speed_delta = -self.adjust_rate * dt_pos

        if speed_delta != 0.0:
            min_fwd = float(self.min_fwd_speed if self.min_fwd_speed is not None else self.min_speed)
            min_bwd = float(self.min_bwd_speed if self.min_bwd_speed is not None else self.min_speed)
            min_lat = float(self.min_lat_speed if self.min_lat_speed is not None else self.min_speed)
            min_yaw = float(self.min_yaw_speed if self.min_yaw_speed is not None else self.min_speed)
            if "w" in keys:
                self.fwd_speed = min(self.max_fwd_speed, max(min_fwd, self.fwd_speed + speed_delta))
            if "s" in keys:
                self.bwd_speed = min(self.max_bwd_speed, max(min_bwd, self.bwd_speed + speed_delta))
            if "a" in keys or "d" in keys:
                self.lat_speed = min(self.max_lat_speed, max(min_lat, self.lat_speed + speed_delta))
            if "q" in keys or "e" in keys:
                self.yaw_speed = min(self.max_yaw_speed, max(min_yaw, self.yaw_speed + speed_delta))

        if self.enable_height_cmd:
            assert self.target_height_goal is not None
            assert self.target_height is not None
            if "u" in keys and "j" not in keys:
                self.target_height_goal = min(self.height_max, self.target_height_goal + self.height_rate * dt_pos)
            elif "j" in keys and "u" not in keys:
                self.target_height_goal = max(self.height_min, self.target_height_goal - self.height_rate * dt_pos)

            max_h_step = max(0.0, self.height_rate * dt_pos)
            h_diff = self.target_height_goal - self.target_height
            if abs(h_diff) <= max_h_step:
                self.target_height = self.target_height_goal
            else:
                self.target_height += max_h_step if h_diff > 0.0 else -max_h_step
        else:
            self.target_height_goal = self.nominal_height
            self.target_height = self.nominal_height

        if self.enable_pitch_cmd:
            pitch_up = ("t" in keys) or ("right" in keys)
            pitch_down = ("g" in keys) or ("left" in keys)
            if pitch_up and not pitch_down:
                self.target_pitch_goal = min(self.pitch_max, self.target_pitch_goal + self.pitch_rate * dt_pos)
            elif pitch_down and not pitch_up:
                self.target_pitch_goal = max(self.pitch_min, self.target_pitch_goal - self.pitch_rate * dt_pos)

            min_deep = compute_g1_deep_min_pitch(
                float(self.target_height),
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
            eff_p_goal = min(self.pitch_max, max(self.pitch_min, max(self.target_pitch_goal, min_req_pitch)))
            max_p_step = max(0.0, self.pitch_rate * dt_pos)
            p_diff = eff_p_goal - self.target_pitch
            if abs(p_diff) <= max_p_step:
                self.target_pitch = eff_p_goal
            else:
                self.target_pitch += max_p_step if p_diff > 0.0 else -max_p_step
        else:
            self.target_pitch_goal = 0.0
            self.target_pitch = 0.0

        if self.enable_height_cmd and float(self.target_height) < (self.walk_min_height - 1e-4):
            return np.zeros(3, dtype=np.float64)

        vx = (self.fwd_speed if "w" in keys else 0.0) - (self.bwd_speed if "s" in keys else 0.0)
        vy = (self.lat_speed if "a" in keys else 0.0) - (self.lat_speed if "d" in keys else 0.0)
        wz = (self.yaw_speed if "q" in keys else 0.0) - (self.yaw_speed if "e" in keys else 0.0)
        return np.array([vx, vy, wz], dtype=np.float64)
