"""Unitree G1 ヒューマノイドロボットの強化学習・シミュレーション向け統合 API．"""

from __future__ import annotations

import math
import os
from pathlib import Path
import random
import sys
from typing import Any

import genesis as gs
import numpy as np
import torch
import yaml
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from gym_modules.env.terrain import TerrainGenerator
from gym_modules.file_path_solver import mjcf_path_solver, urdf_path_solver

_DEFAULT_KNEEL_LEG_JOINTS: tuple[str, ...] = (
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

# Unitree G1 下肢機構定数（g1_23dof.xml / g1_29dof.xml 共通実測値 [m]）
_G1_HIP_Z_REL: float = -0.10270
_G1_THIGH_LEN: float = 0.33660
_G1_SHIN_LEN: float = 0.30001
_G1_SOLE_Z_OFF: float = 0.05256


def _solve_g1_kneel_leg_angles(
    heights: torch.Tensor,
    pitches: torch.Tensor,
    kneel_side: torch.Tensor,
    kneel_threshold_height: float,
    height_min: float,
    knee_height_offset: float = 0.066,
) -> dict[str, torch.Tensor]:
    """GPU ベクトル化 3D 解析的 IK で片膝立ち目標脚関節角（左右 12 関節 [rad]）を算出する．

    Parameters
    ----------
    heights : torch.Tensor
        目標骨盤高さコマンド [B] [m]．
    pitches : torch.Tensor
        目標骨盤ピッチコマンド [B] [rad]．
    kneel_side : torch.Tensor
        片膝立ち方向 [B]（``>= 0`` で左足前・右膝接地，``< 0`` で右足前・左膝接地）．
    kneel_threshold_height : float
        片膝立ち遷移開始閾値高さ [m]．
    height_min : float
        許容最小ベース高さ [m]．
    knee_height_offset : float, default=0.070
        膝リンク接地時の膝関節原点高さ [m]（MJCF メッシュ最下端距離基準）．

    Returns
    -------
    dict[str, torch.Tensor]
        G1 下肢 12 関節名（``left_*`` / ``right_*``）から目標角テンソル [B] への写像．
    """
    side = torch.where(kneel_side >= 0.0, 1.0, -1.0)
    span = max(1e-3, float(kneel_threshold_height) - float(height_min))
    alpha = torch.clamp((float(kneel_threshold_height) - heights) / span, 0.0, 1.0)

    # IK 内部参照ピッチは前脚 hip_pitch 可動域余裕を保ちつつ deep_min_pitch (<=0.55) へ一致させるため [0.12, 0.58] rad へ射影
    theta_p = torch.clamp(pitches, min=0.12, max=0.58)
    sin_tp = torch.sin(theta_p)
    cos_tp = torch.cos(theta_p)
    x_hip = _G1_HIP_Z_REL * sin_tp
    z_hip = heights + _G1_HIP_Z_REL * cos_tp

    # 1. 前脚（支持足）：立位近い垂直脛で足首負荷を軽減＋内寄せ 3D ロール安定化＋足底水平
    dx_f = 0.185 + 0.015 * alpha
    dy_f_shift = -0.038 * side
    dx_rel = dx_f - x_hip
    dz_rel = _G1_SOLE_Z_OFF - z_hip

    dist_sag = torch.hypot(dx_rel, dz_rel)
    bf = torch.atan2(dy_f_shift, torch.clamp(dist_sag, min=0.12))
    cos_bf = torch.clamp(torch.cos(bf), min=0.70)
    dz_rot = dz_rel / cos_bf

    r2 = dx_rel * dx_rel + dz_rot * dz_rot
    r_max = _G1_THIGH_LEN + _G1_SHIN_LEN - 5.0e-3
    r_min = abs(_G1_THIGH_LEN - _G1_SHIN_LEN) + 5.0e-3
    r = torch.clamp(torch.sqrt(torch.clamp(r2, min=1.0e-8)), min=r_min, max=r_max)
    r2_safe = r * r

    alpha_leg = torch.atan2(-dx_rel, -dz_rot)
    cos_b1 = torch.clamp(
        (_G1_THIGH_LEN**2 + r2_safe - _G1_SHIN_LEN**2) / (2.0 * _G1_THIGH_LEN * r),
        -1.0,
        1.0,
    )
    b1 = torch.acos(cos_b1)
    cos_kn = torch.clamp(
        (_G1_THIGH_LEN**2 + _G1_SHIN_LEN**2 - r2_safe) / (2.0 * _G1_THIGH_LEN * _G1_SHIN_LEN),
        -1.0,
        1.0,
    )
    kn_f = math.pi - torch.acos(cos_kn)
    phi1_f = alpha_leg - b1
    phi2_f = phi1_f + kn_f

    # R_rel = Ry(-theta_p) @ Rx(bf) @ Ry(phi1_f) = Ry(hp_f) @ Rx(hr_f) @ Rz(hy_f)
    c_bf, s_bf = torch.cos(bf), torch.sin(bf)
    c_p1, s_p1 = torch.cos(phi1_f), torch.sin(phi1_f)
    r10 = s_bf * s_p1
    r11 = c_bf
    r12 = -s_bf * c_p1
    # col2 of Rx(bf)@Ry(phi1) is [sin(phi1), -sin(bf)*cos(phi1), cos(bf)*cos(phi1)]
    c0_2 = s_p1
    c2_2 = c_bf * c_p1
    r_02 = cos_tp * c0_2 - sin_tp * c2_2
    r_12 = r12
    r_22 = sin_tp * c0_2 + cos_tp * c2_2

    hr_f = torch.asin(torch.clamp(-r_12, -0.999, 0.999))
    hp_f = torch.atan2(r_02, r_22)
    hy_f = torch.atan2(r10, r11)
    ap_f = -phi2_f
    ar_f = -bf

    # 2. 後脚（膝＋足先両接地）：脛角 phi_shin_r=1.76 rad により膝と足先接触球（z_toe == 0）を同時に接地し，足首負荷も中立付近（ap_r ≈ -0.14 rad）に低減
    dy_r_shift = 0.02 * side
    br = torch.asin(torch.clamp(dy_r_shift / _G1_THIGH_LEN, -0.5, 0.5))
    c_br, s_br = torch.cos(br), torch.sin(br)
    cos_phi1_r = torch.clamp(-(float(knee_height_offset) - z_hip) / (_G1_THIGH_LEN * c_br), -0.999, 0.999)
    phi1_r = torch.acos(cos_phi1_r)

    c_pr, s_pr = torch.cos(phi1_r), torch.sin(phi1_r)
    rr10 = s_br * s_pr
    rr11 = c_br
    rr12 = -s_br * c_pr
    cr0_2 = s_pr
    cr2_2 = c_br * c_pr
    rr_02 = cos_tp * cr0_2 - sin_tp * cr2_2
    rr_22 = sin_tp * cr0_2 + cos_tp * cr2_2

    hr_r = torch.asin(torch.clamp(-rr12, -0.999, 0.999))
    hp_r = torch.atan2(rr_02, rr_22)
    hy_r = torch.atan2(rr10, rr11)
    # G1 MJCF 足首ピッチ中心 -> つま先接触球中心オフセット (dx=+0.12 m, dz=-0.04756 m -> L=0.12908 m, alpha=0.3773 rad, r=0.005 m)
    shin_len_r = 0.30001
    toe_len_r = 0.12908
    toe_alpha_r = 0.3773
    toe_radius_r = 0.005
    phi_shin_r = 1.76
    kn_r = torch.clamp(phi_shin_r - phi1_r, min=0.35, max=2.60)
    phi_shin_eff = phi1_r + kn_r
    z_ap_r = float(knee_height_offset) - shin_len_r * torch.cos(phi_shin_eff)
    rhs_toe = torch.clamp((z_ap_r - toe_radius_r) / toe_len_r, -0.999, 0.999)
    # 閉形式 Root 1（底屈側つま先接地：可動域中央付近 ap_r ≈ -0.138 rad で足首負荷・限界衝突を回避）
    phi_foot_r = (float(torch.pi) - torch.asin(rhs_toe)) - toe_alpha_r
    ap_raw = phi_foot_r - phi_shin_eff
    ap_r = torch.clamp(torch.atan2(torch.sin(ap_raw), torch.cos(ap_raw)), min=-0.80, max=0.45)
    ar_r = torch.zeros_like(kn_r)

    is_left_front = kneel_side >= 0.0
    return {
        "left_hip_pitch_joint": torch.where(is_left_front, hp_f, hp_r),
        "left_hip_roll_joint": torch.where(is_left_front, hr_f, hr_r),
        "left_hip_yaw_joint": torch.where(is_left_front, hy_f, hy_r),
        "left_knee_joint": torch.where(is_left_front, kn_f, kn_r),
        "left_ankle_pitch_joint": torch.where(is_left_front, ap_f, ap_r),
        "left_ankle_roll_joint": torch.where(is_left_front, ar_f, ar_r),
        "right_hip_pitch_joint": torch.where(is_left_front, hp_r, hp_f),
        "right_hip_roll_joint": torch.where(is_left_front, hr_r, hr_f),
        "right_hip_yaw_joint": torch.where(is_left_front, hy_r, hy_f),
        "right_knee_joint": torch.where(is_left_front, kn_r, kn_f),
        "right_ankle_pitch_joint": torch.where(is_left_front, ap_r, ap_f),
        "right_ankle_roll_joint": torch.where(is_left_front, ar_r, ar_f),
    }


_CLOCK_MIRROR_PERM: tuple[int, ...] = (2, 3, 0, 1)
_MIRROR_SPEC_CACHE: dict[tuple[str, ...], tuple[tuple[int, ...], tuple[float, ...]]] = {}

# 物理ソルバー発散検知・算術オーバーフロー防止上限（正常運動では到達せず 2 乗爆発前に捕捉）
_MAX_SAFE_BASE_POS_OFFSET: float = 100.0
_MAX_SAFE_BASE_LIN_VEL: float = 50.0
_MAX_SAFE_BASE_ANG_VEL: float = 100.0
_MAX_SAFE_QUAT_COMPONENT: float = 100.0
_MAX_SAFE_DOF_POS: float = 50.0
_MAX_SAFE_DOF_VEL: float = 150.0
_MAX_SAFE_DOF_ACC: float = 5.0e4
_MAX_SAFE_DOF_TORQUE: float = 2.0e3
_MAX_SAFE_PD_DEMAND: float = 5.0e3
_MAX_SAFE_FEET_VEL: float = 50.0
_MAX_SAFE_FEET_CLEAR_Z: float = 20.0
_MAX_SAFE_FEET_DIST: float = 20.0
_MAX_SAFE_CONTACT_FORCE: float = 2.0e4
_MAX_SAFE_PUSH_VEL_XY: float = 6.0
_QUAT_NORM_EPS: float = 1.0e-8


def _build_g1_mirror_spec(joint_names: tuple[str, ...]) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """関節名リストから XZ 平面左右対称の置換インデックス列と符号反転係数を動的構築・キャッシュする．"""
    cached = _MIRROR_SPEC_CACHE.get(joint_names)
    if cached is not None:
        return cached

    if not joint_names:
        raise ValueError("g1_symmetry_augmentation requires non-empty env.joint_names")

    name_to_idx = {name: idx for idx, name in enumerate(joint_names)}
    perm_list: list[int] = []
    sign_list: list[float] = []
    for name in joint_names:
        if name.startswith("left_"):
            partner = f"right_{name[len('left_'):]}"
        elif name.startswith("right_"):
            partner = f"left_{name[len('right_'):]}"
        else:
            partner = name

        if partner not in name_to_idx:
            raise ValueError(f"Mirror partner joint '{partner}' not found for '{name}' in env.joint_names")

        perm_list.append(name_to_idx[partner])
        sign_list.append(-1.0 if ("roll" in name or "yaw" in name) else 1.0)

    n = len(joint_names)
    if not all(perm_list[perm_list[i]] == i for i in range(n)):
        raise ValueError(f"Constructed mirror permutation is not an involution: {perm_list}")
    if not all(sign_list[i] * sign_list[perm_list[i]] == 1.0 for i in range(n)):
        raise ValueError("Constructed mirror signs are inconsistent across paired joints")

    spec = (tuple(perm_list), tuple(sign_list))
    _MIRROR_SPEC_CACHE[joint_names] = spec
    return spec


def g1_symmetry_augmentation(
    env: Any,
    obs: TensorDict | None,
    actions: torch.Tensor | None,
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """rsl_rl Symmetry 拡張向けの XZ 平面左右対称データ拡張・ミラー損失関数（12 / 23 / 29-DOF 両対応）．

    Parameters
    ----------
    env : Any
        UnitreeG1 環境インスタンス．
    obs : TensorDict or None
        観測バッチ（``{"policy": [B, history_len * single_obs_dim]}``，任意で ``"privileged": [B, 200]`` を含む）．
    actions : torch.Tensor or None
        アクションバッチ（``[B, num_actions]``）．

    Returns
    -------
    tuple[TensorDict | None, torch.Tensor | None]
        元データと左右反転データをバッチ次元に結合した拡張テンソル群．
    """
    action_names_attr = getattr(env, "action_joint_names", None)
    if action_names_attr:
        joint_names = tuple(action_names_attr)
    else:
        all_joint_names = tuple(getattr(env, "joint_names", ()))
        hint_actions = int(getattr(env, "num_actions", len(all_joint_names)))
        if len(all_joint_names) > hint_actions == 12:
            joint_names = all_joint_names[:12]
        else:
            joint_names = all_joint_names

    perm_tuple, signs_tuple = _build_g1_mirror_spec(joint_names)
    n_act = len(perm_tuple)
    env_num_actions = int(getattr(env, "num_actions", n_act))
    if env_num_actions != n_act:
        raise ValueError(
            f"g1_symmetry_augmentation joint count mismatch: len(action_joint_names)={n_act} != num_actions={env_num_actions}"
        )

    obs_aug: TensorDict | None = None
    if obs is not None:
        policy_obs = obs["policy"]
        device = policy_obs.device
        dtype = policy_obs.dtype
        batch_size = policy_obs.shape[0]
        history_len = int(getattr(env, "history_len", 5))
        single_dim = policy_obs.shape[1] // history_len
        base_overhead = single_dim - 3 * n_act
        dim_flags = {
            13: (False, False, False),
            14: (True, False, False),
            15: (True, True, False),
            16: (False, False, True),
            17: (True, False, True),
            18: (True, True, True),
        }
        arm_indices = tuple(getattr(env, "_arm_indices", ()))
        all_joint_names = tuple(getattr(env, "joint_names", ()))
        if base_overhead in dim_flags:
            has_upper_obs = False
            n_upper = 0
            upper_perm_tuple: tuple[int, ...] = ()
            upper_signs_tuple: tuple[float, ...] = ()
            has_height_cmd, has_pitch_cmd, has_lin_vel = dim_flags[base_overhead]
        elif arm_indices and len(all_joint_names) > max(arm_indices) and (base_overhead - len(arm_indices)) in dim_flags:
            has_upper_obs = True
            n_upper = len(arm_indices)
            upper_names = tuple(all_joint_names[i] for i in arm_indices)
            upper_perm_tuple, upper_signs_tuple = _build_g1_mirror_spec(upper_names)
            has_height_cmd, has_pitch_cmd, has_lin_vel = dim_flags[base_overhead - n_upper]
        elif (
            not arm_indices
            and len(all_joint_names) > n_act
            and (base_overhead - (len(all_joint_names) - n_act)) in dim_flags
        ):
            upper_names = tuple(all_joint_names[n_act:])
            n_upper = len(upper_names)
            has_upper_obs = True
            upper_perm_tuple, upper_signs_tuple = _build_g1_mirror_spec(upper_names)
            has_height_cmd, has_pitch_cmd, has_lin_vel = dim_flags[base_overhead - n_upper]
        else:
            raise ValueError(
                f"g1_symmetry_augmentation unsupported single_dim={single_dim} for n_act={n_act} "
                f"(expected 3*n_act + {{13..18}} or + upper_obs)"
            )

        perm = torch.tensor(perm_tuple, device=device, dtype=torch.long)
        signs = torch.tensor(signs_tuple, device=device, dtype=dtype)
        cmd_signs = torch.tensor([1.0, -1.0, -1.0], device=device, dtype=dtype)
        grav_signs = torch.tensor([1.0, -1.0, 1.0], device=device, dtype=dtype)
        ang_signs = torch.tensor([-1.0, 1.0, -1.0], device=device, dtype=dtype)
        lin_signs = torch.tensor([1.0, -1.0, 1.0], device=device, dtype=dtype)
        clock_perm = torch.tensor(_CLOCK_MIRROR_PERM, device=device, dtype=torch.long)

        frames = policy_obs.view(batch_size, history_len, single_dim)
        mirrored_frames = torch.empty_like(frames)
        mirrored_frames[..., 0:3] = frames[..., 0:3] * cmd_signs
        off = 3
        if has_height_cmd:
            mirrored_frames[..., off : off + 1] = frames[..., off : off + 1]
            off += 1
        if has_pitch_cmd:
            # 目標骨盤ピッチ角は XZ 平面対称不変量（符号 +1.0）
            mirrored_frames[..., off : off + 1] = frames[..., off : off + 1]
            off += 1
        mirrored_frames[..., off : off + 3] = frames[..., off : off + 3] * grav_signs
        mirrored_frames[..., off + 3 : off + 6] = frames[..., off + 3 : off + 6] * ang_signs
        off += 6
        if has_lin_vel:
            mirrored_frames[..., off : off + 3] = frames[..., off : off + 3] * lin_signs
            off += 3
        mirrored_frames[..., off : off + n_act] = frames[..., off : off + n_act][..., perm] * signs
        mirrored_frames[..., off + n_act : off + 2 * n_act] = (
            frames[..., off + n_act : off + 2 * n_act][..., perm] * signs
        )
        mirrored_frames[..., off + 2 * n_act : off + 3 * n_act] = (
            frames[..., off + 2 * n_act : off + 3 * n_act][..., perm] * signs
        )
        if has_upper_obs:
            upper_perm = torch.tensor(upper_perm_tuple, device=device, dtype=torch.long)
            upper_signs = torch.tensor(upper_signs_tuple, device=device, dtype=dtype)
            u_off = off + 3 * n_act
            mirrored_frames[..., u_off : u_off + n_upper] = (
                frames[..., u_off : u_off + n_upper][..., upper_perm] * upper_signs
            )
        c_off = off + 3 * n_act + n_upper
        mirrored_frames[..., c_off : c_off + 4] = frames[..., c_off : c_off + 4][..., clock_perm]

        mirrored_policy = mirrored_frames.reshape(batch_size, -1)
        obs_dict: dict[str, torch.Tensor] = {
            "policy": torch.cat([policy_obs, mirrored_policy], dim=0),
        }
        if "privileged" in obs.keys():
            priv = obs["privileged"]
            p_dev = priv.device
            p_dtype = priv.dtype
            force_signs = lin_signs.to(device=p_dev, dtype=p_dtype)
            mirrored_priv = torch.empty_like(priv)
            mirrored_priv[:, 0:187] = priv[:, 0:187].view(batch_size, 17, 11).flip(-1).reshape(batch_size, 187)
            mirrored_priv[:, 187:190] = priv[:, 187:190] * force_signs
            mirrored_priv[:, 190:193] = priv[:, 190:193] * ang_signs.to(device=p_dev, dtype=p_dtype)
            mirrored_priv[:, 193:196] = priv[:, 196:199] * force_signs
            mirrored_priv[:, 196:199] = priv[:, 193:196] * force_signs
            mirrored_priv[:, 199:200] = priv[:, 199:200]
            if priv.shape[1] >= 210:
                mirrored_priv[:, 200:203] = priv[:, 200:203] * force_signs
                mirrored_priv[:, 203] = priv[:, 204]
                mirrored_priv[:, 204] = priv[:, 203]
                mirrored_priv[:, 205:207] = priv[:, 205:207]
                mirrored_priv[:, 207:210] = priv[:, 207:210] * force_signs
                if priv.shape[1] > 210:
                    mirrored_priv[:, 210:] = priv[:, 210:]
            elif priv.shape[1] > 200:
                mirrored_priv[:, 200:] = priv[:, 200:]
            obs_dict["privileged"] = torch.cat([priv, mirrored_priv], dim=0)

        obs_aug = TensorDict(
            obs_dict,
            batch_size=[batch_size * 2],
        )

    actions_aug: torch.Tensor | None = None
    if actions is not None:
        device = actions.device
        dtype = actions.dtype
        perm = torch.tensor(perm_tuple, device=device, dtype=torch.long)
        signs = torch.tensor(signs_tuple, device=device, dtype=dtype)
        mirrored_actions = actions[:, perm] * signs
        actions_aug = torch.cat([actions, mirrored_actions], dim=0)

    return obs_aug, actions_aug


def _bound_finite(x: torch.Tensor, limit: float) -> torch.Tensor:
    """非有限値を安全域へ退避しつつ [-limit, limit] へ制限し，二乗・ノルム計算時の float32 オーバーフローを防ぐ．"""
    cleaned = torch.nan_to_num(x, nan=0.0, posinf=limit, neginf=-limit)
    return torch.clamp(cleaned, min=-limit, max=limit)


def _normalize_quat_safe(q: torch.Tensor) -> torch.Tensor:
    """非有限値やゼロノルムを単位クォータニオン [1, 0, 0, 0] へ退避しつつ安全に正規化する．"""
    finite_mask = torch.isfinite(q).all(dim=-1, keepdim=True)
    q_clean = torch.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0)
    norm = torch.linalg.norm(q_clean, dim=-1, keepdim=True)
    valid = finite_mask & (norm > _QUAT_NORM_EPS)
    identity = torch.zeros_like(q_clean)
    identity[..., 0] = 1.0
    safe_norm = torch.where(valid, norm, torch.ones_like(norm))
    return torch.where(valid, q_clean / safe_norm, identity)


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """ボディ局所座標系のベクトルをクォータニオン (w, x, y, z) でワールド座標系に変換する．"""
    q_unit = _normalize_quat_safe(q)
    w = q_unit[:, 0:1]
    xyz = q_unit[:, 1:4]
    a = v * (2.0 * w**2 - 1.0)
    b = torch.cross(xyz, v, dim=-1) * (2.0 * w)
    c = xyz * (2.0 * torch.sum(xyz * v, dim=-1, keepdim=True))
    return a + b + c


def quat_rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """ワールド座標系のベクトルをクォータニオン (w, x, y, z) を用いてボディ局所座標系に変換する．"""
    q_unit = _normalize_quat_safe(q)
    w = q_unit[:, 0:1]
    xyz = q_unit[:, 1:4]
    a = v * (2.0 * w**2 - 1.0)
    b = torch.cross(xyz, v, dim=-1) * (2.0 * w)
    c = xyz * (2.0 * torch.sum(xyz * v, dim=-1, keepdim=True))
    return a - b + c


def get_gravity_orientation(q: torch.Tensor) -> torch.Tensor:
    """ワールド重力ベクトル [0, 0, -1] をロボット局所ベースフレームに射影する．"""
    q_unit = _normalize_quat_safe(q)
    w = q_unit[:, 0]
    x = q_unit[:, 1]
    y = q_unit[:, 2]
    z = q_unit[:, 3]
    gx = -2.0 * (x * z - w * y)
    gy = -2.0 * (y * z + w * x)
    gz = -(1.0 - 2.0 * (x**2 + y**2))
    return torch.stack([gx, gy, gz], dim=-1)


def quat_to_rpy(q: torch.Tensor) -> torch.Tensor:
    """クォータニオン (w, x, y, z) をロール，ピッチ，ヨー角 [rad] に変換する．"""
    q_unit = _normalize_quat_safe(q)
    w = q_unit[:, 0]
    x = q_unit[:, 1]
    y = q_unit[:, 2]
    z = q_unit[:, 3]
    r32 = 2.0 * (y * z + w * x)
    r33 = 1.0 - 2.0 * (x**2 + y**2)
    r31 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (y**2 + z**2)
    roll = torch.atan2(r32, r33)
    pitch = torch.asin(-torch.clamp(r31, -0.999999, 0.999999))
    yaw = torch.atan2(r21, r11)
    return torch.stack([roll, pitch, yaw], dim=-1)


def rpy_to_quat(rpy: torch.Tensor) -> torch.Tensor:
    """ロール，ピッチ，ヨー角 [rad]（extrinsic XYZ）をクォータニオン (w, x, y, z) に変換する．"""
    half = 0.5 * rpy
    cr = torch.cos(half[..., 0])
    sr = torch.sin(half[..., 0])
    cp = torch.cos(half[..., 1])
    sp = torch.sin(half[..., 1])
    cy = torch.cos(half[..., 2])
    sy = torch.sin(half[..., 2])
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return torch.stack([w, x, y, z], dim=-1)


class UnitreeG1(VecEnv):
    """Unitree G1（23-DOF / 29-DOF）のエンティティ制御および並列 GPU 強化学習環境を一括管理する統合クラス．

    Parameters
    ----------
    scene : genesis.Scene, optional
        外部で生成された Scene．指定された場合は単一ロボットエンティティ制御モードとして動作する．
        None の場合は並列強化学習環境モードとして自律的に Scene および並列環境群を構築する．
    config : dict or str, optional
        ロボット構成設定辞書または YAML ファイルのパス．None の場合は ``config/robot/unitree_g1_23dof.yaml`` を使用する．
    env_cfg : dict or str, optional
        強化学習環境設定辞書または YAML ファイルのパス．None の場合は ``config/env/g1_walk.yaml`` を使用する．
    terrain_cfg : str, optional
        地形検証用 YAML 設定ファイルのパス．None の場合は基底 Plane のみを配置する．
    num_envs : int, optional
        並列環境数．None の場合は env_cfg の設定値（既定 4096）を使用する．
    device : str or torch.device, optional
        テンソル演算を実行するデバイス．既定値は "cuda:0"（利用不可時は "cpu"）．
    show_viewer : bool, optional
        Genesis ビューアを表示するかどうか．既定値は False．
    record : bool, optional
        評価録画用カメラを初期化するかどうか．既定値は False．
    camera_env_idx : int, optional
        カメラ追従・ビューア初期注視対象の環境インデックス．None の場合はランダムに抽選する．
    spawn_pos : tuple of float, optional
        単一モード時の初期スポーン位置 (x, y, z) [m]．
    spawn_quat : tuple of float, optional
        単一モード時の初期スポーン姿勢クォータニオン (w, x, y, z)．

    Notes
    -----
    rsl_rl.env.VecEnv を直接継承しており，robot.env プロパティ経由でも自分自身（VecEnv）を
    透過的に取得できるため，OnPolicyRunner(env=robot.env) および OnPolicyRunner(env=robot)
    の双方に対応する．
    通常の標準出力は行わず，警告時のみ標準エラーへ英語の CAUTION を出力する．
    """

    def __init__(
        self,
        scene: gs.Scene | None = None,
        config: dict[str, Any] | str | None = None,
        env_cfg: dict[str, Any] | str | None = None,
        terrain_cfg: str | None = None,
        num_envs: int | None = None,
        device: str | torch.device = "cuda:0",
        show_viewer: bool = False,
        record: bool = False,
        camera_env_idx: int | None = None,
        spawn_pos: tuple[float, float, float] | list[float] | None = None,
        spawn_quat: tuple[float, float, float, float] | list[float] | None = None,
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.show_viewer = show_viewer
        self.record = record
        self._camera: Any | None = None
        self._is_recording: bool = False
        self._cfg = self._load_config(config, "config/robot/unitree_g1_23dof.yaml")

        self._joint_names: list[str] = list(self._cfg.get("joint_names", []))
        self._leg_indices: tuple[int, ...] = tuple(
            idx for idx, name in enumerate(self._joint_names) if any(k in name for k in ("hip_", "knee", "ankle_"))
        )
        self._arm_indices: tuple[int, ...] = tuple(
            idx
            for idx, name in enumerate(self._joint_names)
            if any(k in name for k in ("waist_", "shoulder_", "elbow", "wrist_"))
        )
        self.control_scope: str = "full_body"
        self._action_indices: tuple[int, ...] = tuple(range(self.num_dofs))
        self._action_idx_tensor: torch.Tensor = torch.tensor(self._action_indices, device=self.device, dtype=torch.long)
        self._arm_idx_tensor: torch.Tensor | None = (
            torch.tensor(self._arm_indices, device=self.device, dtype=torch.long) if self._arm_indices else None
        )
        self._knee_indices: tuple[int, ...] = tuple(
            idx for idx, name in enumerate(self._joint_names) if "knee" in name
        )
        self._knee_idx_tensor: torch.Tensor | None = (
            torch.tensor(self._knee_indices, device=self.device, dtype=torch.long) if self._knee_indices else None
        )
        self._squat_relax_act_mask: torch.Tensor | None = None
        self._squat_hip_align_act_mask: torch.Tensor | None = None
        self._kneel_sagittal_act_mask: torch.Tensor | None = None
        self._kneel_leg_dof_map: dict[str, int] = {}
        self._upper_pose_scale: torch.Tensor | None = None
        self._action_scale: float = float(self._cfg.get("default_action_scale", self._cfg.get("action_scale", 0.22)))
        self._action_scales: torch.Tensor | None = None
        self.foot_height_offset: float = float(self._cfg.get("foot_height_offset", 0.035))
        self._motor_dofs: list[int] = []
        self._default_dof_pos: torch.Tensor | None = None
        self._base_kp: torch.Tensor | None = None
        self._base_kd: torch.Tensor | None = None
        self._effort_limit: torch.Tensor | None = None
        self._dof_lower_limits: torch.Tensor | None = None
        self._dof_upper_limits: torch.Tensor | None = None
        self._dof_soft_lower_limits: torch.Tensor | None = None
        self._dof_soft_upper_limits: torch.Tensor | None = None
        self._pose_std_standing: torch.Tensor | None = None
        self._pose_std_walking: torch.Tensor | None = None
        self._pose_std_running: torch.Tensor | None = None
        self._arm_static_indices: list[int] = []
        self._arm_static_idx_tensor: torch.Tensor | None = None
        self._left_sh_pitch_idx: int = -1
        self._right_sh_pitch_idx: int = -1
        self._left_foot_idx: int = -1
        self._right_foot_idx: int = -1
        self._left_knee_idx: int = -1
        self._right_knee_idx: int = -1
        self._left_hip_yaw_idx: int = -1
        self._right_hip_yaw_idx: int = -1
        self._torso_idx: int = -1
        self._batched_physics_info: bool = False
        self._base_armature: torch.Tensor | None = None
        self._base_damping: torch.Tensor | None = None
        self._base_frictionloss: torch.Tensor | None = None
        self._dr_mass_link_ids: list[int] = []
        self._dr_wrist_link_ids: list[int] = []
        self._base_link_mass: torch.Tensor | None = None
        self._base_wrist_mass: torch.Tensor | None = None
        self._base_link_com: torch.Tensor | None = None
        self._is_setup: bool = False
        self._terrain: TerrainGenerator | None = None
        self._fixed_command: torch.Tensor | None = None
        self._fixed_height: float | None = None
        self._fixed_pitch: float | None = None
        self._fixed_upper_arm_targets: torch.Tensor | None = None
        self.enable_height_cmd: bool = False
        self.enable_pitch_cmd: bool = False
        self.include_upper_body_obs: bool = False
        self.include_dr_privileged: bool = False
        self._upper_obs_dim: int = 0
        self.randomize_upper_arms: bool = False
        self.randomize_joint_offset: bool = False
        self.joint_offset_range: tuple[float, float] = (-0.03, 0.03)
        self.curriculum_mode: str = "time"
        self.curriculum_gate_track_lin: float = 0.55
        self.curriculum_gate_ep_len: float = 550.0
        self.curriculum_gate_step_rate: float = 4.0e-5
        self.curriculum_dr_delay: float = 0.25
        self._curriculum_level: float = 0.0
        self._curriculum_track_lin_ema: float = 0.0
        self._curriculum_ep_len_ema: float = 0.0
        self.enable_push: bool = not record
        self._eval_push_override: bool = False
        self.enable_debug_vectors: bool = False
        self.common_step_counter: int = 0
        self._spawn_pos: tuple[float, float, float] = tuple(
            float(v) for v in (spawn_pos if spawn_pos is not None else self._cfg.get("spawn_pos", [0.0, 0.0, 0.793]))
        )
        self._spawn_quat: tuple[float, float, float, float] = tuple(
            float(v) for v in (spawn_quat if spawn_quat is not None else self._cfg.get("spawn_quat", [1.0, 0.0, 0.0, 0.0]))
        )

        if scene is not None:
            # 単一ロボットエンティティ制御モード（tests/check_genesis.py 等向け）
            self._is_env_mode = False
            self._scene = scene
            self.num_envs = 1
            self.camera_env_idx = 0
            sim_dt_attr = getattr(getattr(scene, "sim", None), "dt", None)
            self.dt = float(sim_dt_attr if sim_dt_attr is not None else 0.01)
            self.reward_weights = {}
            if self.record:
                self._camera = self._scene.add_camera(
                    res=(1280, 720),
                    pos=(self._spawn_pos[0] + 2.2, self._spawn_pos[1] - 2.2, self._spawn_pos[2] + 0.56),
                    lookat=(self._spawn_pos[0], self._spawn_pos[1], self._spawn_pos[2] - 0.07),
                    fov=45,
                    GUI=False,
                    debug=True,
                )
            self._build_robot_entity(self._spawn_pos, self._spawn_quat)
        else:
            # 強化学習並列ベクトル環境モード
            self._is_env_mode = True
            self.env_cfg = self._load_config(env_cfg, "config/env/g1_walk.yaml")
            self.cfg = {**self.env_cfg, **self._cfg}

            self.num_envs = int(num_envs if num_envs is not None else self.env_cfg.get("num_envs", 4096))
            if camera_env_idx is not None:
                if not (0 <= camera_env_idx < self.num_envs):
                    raise ValueError(f"camera_env_idx must be in range [0, {self.num_envs - 1}], got {camera_env_idx}")
                self.camera_env_idx = int(camera_env_idx)
            else:
                self.camera_env_idx = random.randrange(self.num_envs) if self.num_envs > 1 else 0
            self.sim_dt = float(self.env_cfg.get("sim_dt", 0.005))
            self.sim_substeps = max(1, int(self.env_cfg.get("sim_substeps", 1)))
            self.rigid_iterations = max(1, int(self.env_cfg.get("rigid_iterations", 25)))
            self.enable_self_collision = bool(self.env_cfg.get("enable_self_collision", True))
            self.decimation = int(self.env_cfg.get("decimation", 4))
            self.dt = self.sim_dt * self.decimation

            self.max_episode_length = int(float(self.env_cfg.get("episode_length_s", 20.0)) / self.dt)
            self.episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

            self.history_len = int(self.env_cfg.get("history_len", 5))
            self.control_scope = str(self.env_cfg.get("control_scope", "full_body")).strip().lower()
            if self.control_scope not in ("full_body", "lower_body"):
                raise ValueError(f"Unsupported control_scope '{self.control_scope}' (expected 'full_body' or 'lower_body').")
            self._action_indices = (
                self._leg_indices if self.control_scope == "lower_body" else tuple(range(self.num_dofs))
            )
            self._action_idx_tensor = torch.tensor(self._action_indices, device=self.device, dtype=torch.long)
            self.num_actions = len(self._action_indices)
            self._squat_relax_act_mask = torch.tensor(
                [
                    any(k in self._joint_names[i] for k in ("hip_pitch", "knee", "ankle_pitch"))
                    for i in self._action_indices
                ]
                if self._joint_names
                else [False] * self.num_actions,
                device=self.device,
                dtype=torch.bool,
            )
            self._squat_hip_align_act_mask = torch.tensor(
                [
                    any(k in self._joint_names[i] for k in ("hip_roll", "hip_yaw"))
                    for i in self._action_indices
                ]
                if self._joint_names
                else [False] * self.num_actions,
                device=self.device,
                dtype=torch.bool,
            )
            self._kneel_sagittal_act_mask = torch.tensor(
                [
                    any(k in self._joint_names[i] for k in ("hip_pitch", "knee", "ankle_pitch"))
                    for i in self._action_indices
                ]
                if self._joint_names
                else [False] * self.num_actions,
                device=self.device,
                dtype=torch.bool,
            )
            name_to_dof_idx = {name: idx for idx, name in enumerate(self._joint_names)}
            self._kneel_leg_dof_map = {
                jname: name_to_dof_idx[jname]
                for jname in _DEFAULT_KNEEL_LEG_JOINTS
                if jname in name_to_dof_idx
            }

            height_cfg = self.env_cfg.get("height_commands", {})
            self.enable_height_cmd = bool(height_cfg.get("enabled", False))
            h_range = height_cfg.get("base_height", [0.55, 0.78])
            self.height_cmd_range = (float(h_range[0]), float(h_range[1]))
            self.walk_min_height = float(height_cfg.get("walk_min_height", self.height_cmd_range[0]))
            self.deep_crouch_prob = float(height_cfg.get("deep_crouch_prob", 0.0))
            self.height_nominal_prob = float(height_cfg.get("nominal_prob", 0.25))
            self.height_curriculum_start = float(height_cfg.get("curriculum_start", 0.3))
            self.height_curriculum_iters = max(1, int(height_cfg.get("curriculum_iters", 3000)))
            self.vel_weight_min_scale = float(height_cfg.get("vel_weight_min_scale", 0.5))
            self.vel_sigma_max_scale = float(height_cfg.get("vel_sigma_max_scale", 2.0))
            self.squat_pose_std_threshold = float(height_cfg.get("squat_pose_std_threshold", 0.02))
            self.squat_pose_std_min = float(height_cfg.get("squat_pose_std_min", 1.0))
            self.squat_hip_align_std_min = float(height_cfg.get("squat_hip_align_std_min", 0.0))
            self.standing_knee_min_rad = float(height_cfg.get("standing_knee_min_rad", 0.22))
            self.walking_knee_min_rad = float(height_cfg.get("walking_knee_min_rad", 0.08))
            self.kneel_enabled = bool(height_cfg.get("kneel_enabled", False))
            self.kneel_threshold_height = float(
                height_cfg.get("kneel_threshold_height", min(self.walk_min_height, 0.35))
            )
            self.kneel_exit_hysteresis = float(height_cfg.get("kneel_exit_hysteresis", 0.02))
            self.kneel_prob = float(height_cfg.get("kneel_prob", 0.0))
            self.kneel_pose_std_sagittal = float(height_cfg.get("kneel_pose_std_sagittal", 0.40))
            self.kneel_pose_std_lateral = float(height_cfg.get("kneel_pose_std_lateral", 0.18))
            self.kneel_nominal_feet_distance = float(height_cfg.get("kneel_nominal_feet_distance", 0.182))
            self.kneel_min_feet_distance = float(height_cfg.get("kneel_min_feet_distance", 0.14))
            self.kneel_knee_height_offset = float(height_cfg.get("kneel_knee_height_offset", 0.066))
            self.kneel_ref_slew_rate = float(height_cfg.get("kneel_ref_slew_rate", 2.5))

            pitch_cfg = self.env_cfg.get("pitch_commands", {})
            self.enable_pitch_cmd = bool(pitch_cfg.get("enabled", False))
            p_range = pitch_cfg.get("pelvis_pitch", [-0.25, 0.61])
            self.pitch_cmd_range: tuple[float, float] = (float(p_range[0]), float(p_range[1]))
            self.deep_min_pitch = float(pitch_cfg.get("deep_min_pitch", 0.55))
            self.kneel_pitch_blend_height = float(
                pitch_cfg.get("kneel_pitch_blend_height", max(self.height_cmd_range[0], self.kneel_threshold_height - 0.03))
            )
            self.kneel_min_pitch_start = float(pitch_cfg.get("kneel_min_pitch_start", 0.26))
            self.kneel_min_pitch_end = float(pitch_cfg.get("kneel_min_pitch_end", 0.14))
            self.pitch_nominal_prob = float(pitch_cfg.get("nominal_prob", 0.25))
            self.pitch_curriculum_start = float(pitch_cfg.get("curriculum_start", 0.3))
            self.pitch_curriculum_iters = max(1, int(pitch_cfg.get("curriculum_iters", 3000)))
            self.pitch_pose_std_threshold = float(pitch_cfg.get("pitch_pose_std_threshold", 0.03))

            obs_cfg = self.env_cfg.get("obs", {})
            self.include_actor_lin_vel = bool(obs_cfg.get("include_actor_lin_vel", False))
            self.include_upper_body_obs = (
                bool(obs_cfg.get("include_upper_body_obs", False))
                and self.control_scope == "lower_body"
                and len(self._arm_indices) > 0
            )
            self.include_dr_privileged = bool(obs_cfg.get("include_dr_privileged", False))
            self._upper_obs_dim = len(self._arm_indices) if self.include_upper_body_obs else 0
            cmd_dim = 3 + (1 if self.enable_height_cmd else 0) + (1 if self.enable_pitch_cmd else 0)
            lv_dim = 3 if self.include_actor_lin_vel else 0
            self.single_obs_dim = cmd_dim + 3 + 3 + lv_dim + 3 * self.num_actions + self._upper_obs_dim + 4
            self.num_obs = self.single_obs_dim * self.history_len
            self.num_privileged_obs = 210 if self.include_dr_privileged else 200

            self.reward_weights = self.env_cfg.get("rewards", {})
            self.term_cfg = self.env_cfg.get("termination", {})
            self.obs_scales = self.env_cfg.get("obs_scales", {})
            self.domain_rand_cfg = self.env_cfg.get("domain_rand", {})
            self.orientation_reference = str(self.env_cfg.get("orientation_reference", "torso")).strip().lower()
            self.check_torso_tilt = bool(self.term_cfg.get("check_torso_tilt", True))

            # Domain Randomization 設定の展開
            self.randomize_friction = bool(self.domain_rand_cfg.get("randomize_friction", True))
            fric_range = self.domain_rand_cfg.get("friction_range", [0.4, 1.2])
            self.friction_range = (float(fric_range[0]), float(fric_range[1]))
            self.randomize_pd_gains = bool(self.domain_rand_cfg.get("randomize_pd_gains", True))
            kp_r = self.domain_rand_cfg.get("kp_range", [0.9, 1.1])
            kd_r = self.domain_rand_cfg.get("kd_range", [0.9, 1.1])
            self.kp_range = (float(kp_r[0]), float(kp_r[1]))
            self.kd_range = (float(kd_r[0]), float(kd_r[1]))
            self.randomize_base_mass = bool(self.domain_rand_cfg.get("randomize_base_mass", False))
            mass_r = self.domain_rand_cfg.get("added_mass_range", [-1.0, 3.0])
            self.added_mass_range = (float(mass_r[0]), float(mass_r[1]))
            self.randomize_com_displacement = bool(self.domain_rand_cfg.get("randomize_com_displacement", False))
            com_r = self.domain_rand_cfg.get("com_displacement_range", [-0.03, 0.03])
            self.com_displacement_range = (float(com_r[0]), float(com_r[1]))
            self.randomize_armature = bool(self.domain_rand_cfg.get("randomize_armature", False))
            arm_r = self.domain_rand_cfg.get("armature_scale_range", [0.7, 1.5])
            self.armature_scale_range = (float(arm_r[0]), float(arm_r[1]))
            self.min_armature = max(0.0, float(self.domain_rand_cfg.get("min_armature", 0.01)))
            self.randomize_damping = bool(self.domain_rand_cfg.get("randomize_damping", False))
            damp_r = self.domain_rand_cfg.get("damping_scale_range", [0.7, 1.5])
            self.damping_scale_range = (float(damp_r[0]), float(damp_r[1]))
            self.min_damping = max(0.0, float(self.domain_rand_cfg.get("min_damping", 0.05)))
            self.randomize_frictionloss = bool(self.domain_rand_cfg.get("randomize_frictionloss", False))
            fl_r = self.domain_rand_cfg.get("frictionloss_scale_range", [0.5, 3.0])
            self.frictionloss_scale_range = (float(fl_r[0]), float(fl_r[1]))
            self.randomize_action_delay = bool(self.domain_rand_cfg.get("randomize_action_delay", False))
            self.max_delay_steps = max(0, int(self.domain_rand_cfg.get("max_delay_steps", 1)))
            self.push_robots = bool(self.domain_rand_cfg.get("push_robots", True))
            self.push_interval_s = float(self.domain_rand_cfg.get("push_interval_s", 6.0))
            self.push_interval_steps = max(1, round(self.push_interval_s / self.dt))
            self.max_push_vel_xy = float(self.domain_rand_cfg.get("max_push_vel_xy", 0.35))
            self.push_recovery_duration = float(self.domain_rand_cfg.get("push_recovery_duration_s", 1.8))
            self.randomize_init_pose = bool(self.domain_rand_cfg.get("randomize_init_pose", True))
            self.init_roll_pitch_range = float(self.domain_rand_cfg.get("init_roll_pitch_range", 0.05))
            self.init_yaw_range = float(self.domain_rand_cfg.get("init_yaw_range", 3.14159))
            self.init_dof_pos_noise = float(self.domain_rand_cfg.get("init_dof_pos_noise", 0.05))
            self.add_noise = bool(self.domain_rand_cfg.get("add_noise", True))
            self.ang_vel_noise = float(self.domain_rand_cfg.get("ang_vel_noise", 0.08))
            self.gravity_noise = float(self.domain_rand_cfg.get("gravity_noise", 0.02))
            self.dof_pos_noise = float(self.domain_rand_cfg.get("dof_pos_noise", 0.01))
            self.dof_vel_noise = float(self.domain_rand_cfg.get("dof_vel_noise", 0.30))
            self.randomize_upper_arms = bool(self.domain_rand_cfg.get("randomize_upper_arms", False))
            self.arm_pose_scale = float(self.domain_rand_cfg.get("arm_pose_scale", 0.7))
            self.waist_pose_scale = float(self.domain_rand_cfg.get("waist_pose_scale", 0.85))
            self._upper_pose_scale = (
                torch.tensor(
                    [
                        self.waist_pose_scale if "waist_" in self._joint_names[idx] else self.arm_pose_scale
                        for idx in self._arm_indices
                    ],
                    device=self.device,
                    dtype=torch.float32,
                )
                if self._arm_indices
                else None
            )
            self.arm_nominal_prob = float(self.domain_rand_cfg.get("arm_nominal_prob", 0.25))
            self.arm_curriculum_start = float(self.domain_rand_cfg.get("arm_curriculum_start", 0.3))
            self.arm_curriculum_end = float(self.domain_rand_cfg.get("arm_curriculum_end", 1.0))
            self.arm_curriculum_iters = max(1, int(self.domain_rand_cfg.get("arm_curriculum_iters", 3000)))
            self.arm_slew_rate = float(self.domain_rand_cfg.get("arm_slew_rate", 1.5))

            # 手先付加質量および持続外力レンチ DR 設定
            self.randomize_wrist_mass = bool(self.domain_rand_cfg.get("randomize_wrist_mass", False))
            wm_r = self.domain_rand_cfg.get("wrist_added_mass_range", [0.0, 2.0])
            self.wrist_added_mass_range = (float(wm_r[0]), float(wm_r[1]))
            self.wrist_mass_nominal_prob = float(self.domain_rand_cfg.get("wrist_mass_nominal_prob", 0.25))
            self.randomize_external_wrench = bool(self.domain_rand_cfg.get("randomize_external_wrench", False))
            ew_int = self.domain_rand_cfg.get("external_wrench_interval_range", [4.0, 8.0])
            self.external_wrench_interval_range = (float(ew_int[0]), float(ew_int[1]))
            self.external_wrench_zero_prob = float(self.domain_rand_cfg.get("external_wrench_zero_prob", 0.35))
            ew_xy = self.domain_rand_cfg.get("external_wrench_force_xy", [-15.0, 15.0])
            self.external_wrench_force_xy = (float(ew_xy[0]), float(ew_xy[1]))
            ew_z = self.domain_rand_cfg.get("external_wrench_force_z", [-25.0, 5.0])
            self.external_wrench_force_z = (float(ew_z[0]), float(ew_z[1]))
            self.randomize_joint_offset = bool(self.domain_rand_cfg.get("randomize_joint_offset", False))
            jo_r = self.domain_rand_cfg.get("joint_offset_range", [-0.03, 0.03])
            self.joint_offset_range = (float(jo_r[0]), float(jo_r[1]))

            curriculum_cfg = self.env_cfg.get("curriculum", {})
            self.curriculum_mode = str(curriculum_cfg.get("mode", "time")).strip().lower()
            self.curriculum_gate_track_lin = float(curriculum_cfg.get("gate_track_lin", 0.55))
            self.curriculum_gate_ep_len = float(curriculum_cfg.get("gate_ep_len", 550.0))
            self.curriculum_gate_step_rate = float(curriculum_cfg.get("gate_step_rate", 4.0e-5))
            self.curriculum_dr_delay = float(curriculum_cfg.get("dr_delay", 0.25))
            self.enable_velocity_curriculum = bool(curriculum_cfg.get("enable_velocity_curriculum", True))
            self.vel_curriculum_iter = int(curriculum_cfg.get("upgrade_iteration", 3000))

            gait_cfg = self.env_cfg.get("gait", {})
            self.gait_period = float(gait_cfg.get("period", 0.6))
            self.gait_freq = float(gait_cfg.get("frequency", 1.0 / max(1e-6, self.gait_period)))
            self.gait_duty_threshold = float(gait_cfg.get("duty_threshold", 0.56))
            self.gait_cmd_threshold = float(gait_cfg.get("command_threshold", 0.1))
            self.walking_threshold = float(gait_cfg.get("walking_threshold", 0.1))
            self.running_threshold = float(gait_cfg.get("running_threshold", 1.5))
            self.swing_height = float(gait_cfg.get("swing_height", 0.10))
            self.nominal_base_height = float(gait_cfg.get("nominal_base_height", 0.78))
            self.nominal_feet_distance = float(gait_cfg.get("nominal_feet_distance", 0.233))
            dist_range = gait_cfg.get("feet_distance_range", [0.17, 0.30])
            self.min_feet_distance = float(dist_range[0])
            self.max_feet_distance = float(dist_range[1])
            self.arm_swing_amp = float(gait_cfg.get("arm_swing_amp", 0.25))

            # コマンド範囲および 6 モード別サンプリング確率設定
            cmd_cfg = self.env_cfg.get("commands", {})
            self.command_ranges = {
                "lin_vel_x": cmd_cfg.get("lin_vel_x", [-0.5, 1.0]),
                "lin_vel_y": cmd_cfg.get("lin_vel_y", [-0.35, 0.35]),
                "ang_vel_yaw": cmd_cfg.get("ang_vel_yaw", [-0.8, 0.8]),
            }
            self.deadband_lin_vel_x = float(cmd_cfg.get("deadband_lin_vel_x", 0.15))
            self.deadband_lin_vel_y = float(cmd_cfg.get("deadband_lin_vel_y", 0.10))
            self.deadband_ang_vel_yaw = float(cmd_cfg.get("deadband_ang_vel_yaw", 0.10))
            self.standing_prob = float(cmd_cfg.get("standing_prob", 0.15))
            self.forward_prob = float(cmd_cfg.get("forward_prob", 0.25))
            self.backward_prob = float(cmd_cfg.get("backward_prob", 0.15))
            self.lateral_prob = float(cmd_cfg.get("lateral_prob", 0.15))
            self.turn_prob = float(cmd_cfg.get("turn_prob", 0.10))
            self.omni_prob = float(cmd_cfg.get("omni_prob", 0.20))
            self.resampling_time_s = float(cmd_cfg.get("resampling_time_s", 8.0))

            # Scene と地形・ロボットの構築
            self._build_vectorized_scene(terrain_cfg)
            self._init_buffers()
            self.reset()
            self._place_viewer_camera()

    @staticmethod
    def _load_config(config: dict[str, Any] | str | None, default_rel_path: str) -> dict[str, Any]:
        """設定を読み込んで辞書として返す．"""
        project_root = Path(os.environ.get("PIXI_PROJECT_ROOT", Path(__file__).resolve().parent.parent))
        if config is None:
            config_path = project_root / default_rel_path
            with config_path.open(encoding="utf-8") as stream:
                loaded = yaml.safe_load(stream)
            if not isinstance(loaded, dict):
                raise ValueError(f"Config at {config_path} must be a mapping")
            return loaded
        elif isinstance(config, str):
            cfg_path = Path(config).expanduser()
            if not cfg_path.is_absolute():
                cfg_path = project_root / cfg_path
            with cfg_path.open(encoding="utf-8") as stream:
                loaded = yaml.safe_load(stream)
            if not isinstance(loaded, dict):
                raise ValueError(f"Config at {cfg_path} must be a mapping")
            return loaded
        elif isinstance(config, dict):
            return config.copy()
        else:
            raise TypeError("config must be a dictionary, file path string, or None")

    def _build_robot_entity(
        self,
        spawn_pos: tuple[float, float, float] | list[float] | None = None,
        spawn_quat: tuple[float, float, float, float] | list[float] | None = None,
    ) -> None:
        """単一ロボットエンティティ（MJCF / URDF）を生成して Scene に追加する．"""
        pos = tuple(spawn_pos) if spawn_pos is not None else tuple(self._spawn_pos)
        quat = tuple(spawn_quat) if spawn_quat is not None else tuple(self._spawn_quat)

        project_root = Path(os.environ.get("PIXI_PROJECT_ROOT", Path(__file__).resolve().parent.parent))
        model_relative = self._cfg.get("mjcf_path") or self._cfg.get(
            "urdf_path", "assets/robots/erasers_g1_description/mjcf/g1_23dof.xml"
        )
        model_source = (project_root / model_relative).resolve()
        if not model_source.exists():
            raise FileNotFoundError(f"Robot description file not found: {model_source}")

        if model_source.suffix.lower() in {".mjcf", ".xml"}:
            robot_description = mjcf_path_solver(str(model_source))
            self._entity = self._scene.add_entity(
                gs.morphs.MJCF(
                    file=robot_description,
                    pos=pos,
                    quat=quat,
                )
            )
        else:
            robot_description = urdf_path_solver(str(model_source))
            self._entity = self._scene.add_entity(
                gs.morphs.URDF(
                    file=robot_description,
                    pos=pos,
                    quat=quat,
                )
            )

    def _build_vectorized_scene(self, terrain_cfg: str | None) -> None:
        """Genesis 並列 Scene，地形，およびロボットエンティティ群を構築する．"""
        if not getattr(gs, "_initialized", False):
            logging_level = self.env_cfg.get("genesis_logging_level", "warning")
            gs.init(logging_level=logging_level)

        sim_options = gs.options.SimOptions(
            dt=self.sim_dt,
            substeps=self.sim_substeps,
        )
        self._batched_physics_info = self.num_envs > 1
        # substep_dt は SimOptions(dt, substeps) から導出されるため RigidOptions.dt は省略し，sim_substeps > 1 との競合を防ぐ
        rigid_options = gs.options.RigidOptions(
            iterations=self.rigid_iterations,
            enable_self_collision=self.enable_self_collision,
            batch_dofs_info=self._batched_physics_info,
            batch_links_info=self._batched_physics_info,
        )

        viewer_options = None
        if self.show_viewer:
            viewer_options = gs.options.ViewerOptions(
                camera_pos=(3.0, -3.0, 1.8),
                camera_lookat=(0.0, 0.0, 0.6),
                camera_fov=45,
                res=(1280, 720),
                refresh_rate=60,
            )

        self._scene = gs.Scene(
            sim_options=sim_options,
            rigid_options=rigid_options,
            viewer_options=viewer_options,
            show_viewer=self.show_viewer,
        )

        # 地形の設定
        project_root = Path(os.environ.get("PIXI_PROJECT_ROOT", Path(__file__).resolve().parent.parent))
        if terrain_cfg:
            cfg_p = Path(terrain_cfg)
            if not cfg_p.is_absolute():
                cfg_p = project_root / cfg_p
            self._terrain = TerrainGenerator(self._scene)
            self._terrain.load_config(str(cfg_p))
            self._scene = self._terrain.generate()
        else:
            self._scene.add_entity(gs.morphs.Plane())

        # 録画用カメラの設定（record 指定時または env_cfg で record=True の場合）
        if self.record or bool(self.env_cfg.get("record", False)):
            cam_res = tuple(self.env_cfg.get("record_res", [1280, 720]))
            cam_pos = tuple(self.env_cfg.get("record_pos", [2.5, -2.5, 1.5]))
            cam_lookat = tuple(self.env_cfg.get("record_lookat", [0.0, 0.0, 0.6]))
            cam_fov = float(self.env_cfg.get("record_fov", 45))
            self._camera = self._scene.add_camera(
                res=cam_res,
                pos=cam_pos,
                lookat=cam_lookat,
                fov=cam_fov,
                GUI=False,
                env_idx=self.camera_env_idx,
                debug=True,
            )

        # ロボットエンティティの生成
        self._build_robot_entity()

        # 並列 Scene のビルド（Terrain 指定時は全環境で単一地形を共有するため env_spacing=(0, 0)）
        if self._terrain is not None:
            env_spacing = (0.0, 0.0)
        else:
            env_spacing = tuple(self.env_cfg.get("env_spacing", [2.5, 2.5]))
        self._scene.build(n_envs=self.num_envs, env_spacing=env_spacing)
        if self._terrain is not None and self.num_envs > 1:
            self._deduplicate_terrain_visual_nodes()

        # ロボット追従カメラの設定
        if self._camera is not None and bool(self.env_cfg.get("record_follow", True)):
            self._camera.follow_entity(self._entity)

        # 関節マッピングおよびゲイン・トルク上限・アクションスケール設定
        self.setup_dofs(device=self.device)

    def _deduplicate_terrain_visual_nodes(self) -> None:
        """並列環境ビルド時に複製された Terrain 視覚ノードの重複インスタンスを退避し単一描画に統一する．"""
        visualizer = getattr(self._scene, "_visualizer", None)
        ctx = getattr(visualizer, "_context", None) if visualizer is not None else None
        if ctx is None or not hasattr(ctx, "rigid_nodes"):
            return
        for entity in getattr(self._scene, "entities", ()):
            if not isinstance(getattr(entity, "main_morph", None), gs.morphs.Terrain):
                continue
            for geom in getattr(entity, "vgeoms", ()):
                node = ctx.rigid_nodes.get(geom.uid)
                if node is None or not getattr(node, "mesh", None) or not node.mesh.primitives:
                    continue
                poses = getattr(node.mesh.primitives[0], "poses", None)
                if poses is not None and len(poses) > 1:
                    dedup_poses = np.array(poses, copy=True)
                    dedup_poses[1:, :3, :3] = 0.0
                    dedup_poses[1:, :3, 3] = np.array([0.0, 0.0, -1000.0], dtype=dedup_poses.dtype)
                    node.mesh.primitives[0].poses = dedup_poses
                    if hasattr(ctx, "jit") and ctx.jit is not None:
                        models = np.ascontiguousarray(dedup_poses.transpose((0, 2, 1)))
                        ctx.jit.update_buffer(node, "model", models)

    def _init_buffers(self) -> None:
        """GPU テンソルバッファを初期化する．"""
        self.commands = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float32)
        self.height_commands = torch.full(
            (self.num_envs,), self.nominal_base_height, device=self.device, dtype=torch.float32
        )
        self.pitch_commands = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.command_time = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.is_standing = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._ext_wrench_force = torch.zeros(self.num_envs, 1, 3, device=self.device, dtype=torch.float32)
        self._ext_wrench_timer = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)

        n_arms = len(self._arm_indices)
        self.upper_arm_targets = torch.zeros(self.num_envs, n_arms, device=self.device, dtype=torch.float32)
        self.upper_arm_cmd = torch.zeros(self.num_envs, n_arms, device=self.device, dtype=torch.float32)
        if self._default_dof_pos is not None and self._arm_idx_tensor is not None and n_arms > 0:
            default_arms = self._default_dof_pos[self._arm_idx_tensor].unsqueeze(0).expand(self.num_envs, -1)
            self.upper_arm_targets.copy_(default_arms)
            self.upper_arm_cmd.copy_(default_arms)

        self.actions = torch.zeros(self.num_envs, self.num_actions, device=self.device, dtype=torch.float32)
        self.last_actions = torch.zeros(self.num_envs, self.num_actions, device=self.device, dtype=torch.float32)
        self.last_last_actions = torch.zeros(self.num_envs, self.num_actions, device=self.device, dtype=torch.float32)
        self._raw_unclipped_actions = torch.zeros(self.num_envs, self.num_actions, device=self.device, dtype=torch.float32)
        self._env_indices = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        delay_len = max(1, self.max_delay_steps + 1)
        self._action_delay_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._action_delay_buf = torch.zeros(
            self.num_envs, delay_len, self.num_actions, device=self.device, dtype=torch.float32
        )
        base_q = (
            self.default_dof_pos.unsqueeze(0).expand(self.num_envs, -1).clone()
            if self._default_dof_pos is not None
            else torch.zeros(self.num_envs, self.num_dofs, device=self.device, dtype=torch.float32)
        )
        self._last_target_dof_pos = base_q
        self._raw_target_dof_pos = base_q.clone()
        self._curr_ref_dof_pos = base_q.clone()
        self._current_kp = (
            self._base_kp.unsqueeze(0).expand(self.num_envs, -1).clone()
            if self._base_kp is not None
            else torch.full((self.num_envs, self.num_dofs), 100.0, device=self.device, dtype=torch.float32)
        )
        self._current_kd = (
            self._base_kd.unsqueeze(0).expand(self.num_envs, -1).clone()
            if self._base_kd is not None
            else torch.full((self.num_envs, self.num_dofs), 2.0, device=self.device, dtype=torch.float32)
        )

        self.dof_pos = torch.zeros(self.num_envs, self.num_dofs, device=self.device, dtype=torch.float32)
        self.dof_vel = torch.zeros(self.num_envs, self.num_dofs, device=self.device, dtype=torch.float32)
        self.last_dof_vel = torch.zeros(self.num_envs, self.num_dofs, device=self.device, dtype=torch.float32)
        self.dof_torques = torch.zeros(self.num_envs, self.num_dofs, device=self.device, dtype=torch.float32)

        self.base_pos = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float32)
        self.base_quat = torch.zeros(self.num_envs, 4, device=self.device, dtype=torch.float32)
        self.base_quat[:, 0] = 1.0
        self.base_lin_vel = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float32)
        self.base_ang_vel = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float32)
        self.torso_quat = torch.zeros(self.num_envs, 4, device=self.device, dtype=torch.float32)
        self.torso_quat[:, 0] = 1.0
        self.torso_ang_vel = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float32)

        self.feet_pos = torch.zeros(self.num_envs, 2, 3, device=self.device, dtype=torch.float32)
        self.feet_quat = torch.zeros(self.num_envs, 2, 4, device=self.device, dtype=torch.float32)
        self.feet_quat[:, :, 0] = 1.0
        self.feet_vel = torch.zeros(self.num_envs, 2, 3, device=self.device, dtype=torch.float32)
        self.feet_ang_vel = torch.zeros(self.num_envs, 2, 3, device=self.device, dtype=torch.float32)
        self.feet_contact_forces = torch.zeros(self.num_envs, 2, 3, device=self.device, dtype=torch.float32)
        self.feet_contact = torch.ones(self.num_envs, 2, device=self.device, dtype=torch.bool)
        self.last_contacts = torch.ones(self.num_envs, 2, device=self.device, dtype=torch.bool)
        self.feet_air_time = torch.zeros(self.num_envs, 2, device=self.device, dtype=torch.float32)

        self.knees_pos = torch.zeros(self.num_envs, 2, 3, device=self.device, dtype=torch.float32)
        self.knees_vel = torch.zeros(self.num_envs, 2, 3, device=self.device, dtype=torch.float32)
        self.knees_contact_forces = torch.zeros(self.num_envs, 2, 3, device=self.device, dtype=torch.float32)
        self.knees_contact = torch.zeros(self.num_envs, 2, device=self.device, dtype=torch.bool)
        self.last_knee_contacts = torch.zeros(self.num_envs, 2, device=self.device, dtype=torch.bool)
        self.kneel_side = torch.ones(self.num_envs, device=self.device, dtype=torch.float32)
        self._is_kneeling_latched = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        self.push_recovery_timer = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.push_vis_timer = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.last_push_vel = torch.zeros(self.num_envs, 2, device=self.device, dtype=torch.float32)

        self.gait_phase = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.obs_history_buf = torch.zeros(
            self.num_envs, self.history_len, self.single_obs_dim, device=self.device, dtype=torch.float32
        )
        self._current_friction = torch.ones(self.num_envs, 1, device=self.device, dtype=torch.float32)
        self._current_wrist_mass_delta = torch.zeros(self.num_envs, 2, device=self.device, dtype=torch.float32)
        self._current_base_mass_delta = torch.zeros(self.num_envs, 2, device=self.device, dtype=torch.float32)
        self._current_torso_com_delta = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float32)
        self._joint_pos_offset = torch.zeros(self.num_envs, self.num_dofs, device=self.device, dtype=torch.float32)

        # height_scan 用ローカル座標グリッド（X: 17点 [-0.8, 0.8], Y: 11点 [-0.5, 0.5]）をキャッシュ
        hs_x = torch.linspace(-0.8, 0.8, 17, device=self.device, dtype=torch.float32)
        hs_y = torch.linspace(-0.5, 0.5, 11, device=self.device, dtype=torch.float32)
        grid_x, grid_y = torch.meshgrid(hs_x, hs_y, indexing="ij")
        self._height_scan_offsets = torch.stack([grid_x, grid_y], dim=-1).reshape(-1, 2)

        self.rew_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.reset_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.timeout_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.fall_down_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.excess_tilt_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._physics_diverged_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._physics_diverged_total: int = 0
        self._physics_diverged_log_calls: int = 0
        self.extras: dict[str, Any] = {}

    @property
    def env(self) -> UnitreeG1:
        """rsl_rl 互換の VecEnv 学習環境インスタンス（自身）を返す．"""
        return self

    @property
    def entity(self) -> Any:
        """Genesis の RigidEntity インスタンスを返す．"""
        return self._entity

    @property
    def num_dofs(self) -> int:
        """可動モータ関節数を返す．"""
        return len(self._joint_names) if self._joint_names else 23

    @property
    def action_joint_names(self) -> list[str]:
        """ポリシー出力対象の関節名リストを返す．"""
        if not self._joint_names:
            return []
        return [self._joint_names[i] for i in self._action_indices]

    @property
    def action_indices(self) -> list[int]:
        """ポリシー出力対象の関節インデックスリストを返す．"""
        return list(self._action_indices)

    @property
    def arm_joint_indices(self) -> list[int]:
        """上肢（肩・肘・手首）関節インデックスリストを返す．"""
        return list(self._arm_indices)

    @property
    def motor_dofs(self) -> list[int]:
        """エンティティ内の可動モータローカル DOF インデックスリストを返す．"""
        return self._motor_dofs.copy()

    @property
    def default_dof_pos(self) -> torch.Tensor:
        """ノミナル立位姿勢の関節角テンソル [rad] を返す．"""
        if self._default_dof_pos is None:
            raise RuntimeError("Robot joints are not set up yet. Call setup_dofs() after scene.build().")
        return self._default_dof_pos

    @property
    def joint_names(self) -> list[str]:
        """可動関節名リストを返す．"""
        return self._joint_names.copy()

    @property
    def left_foot_idx(self) -> int:
        """左足リンクのインデックスを返す．"""
        return self._left_foot_idx

    @property
    def right_foot_idx(self) -> int:
        """右足リンクのインデックスを返す．"""
        return self._right_foot_idx

    @property
    def action_scale(self) -> float:
        """既定のアクションスケーリング係数を返す．"""
        return self._action_scale

    @property
    def action_scales(self) -> torch.Tensor:
        """可動関節別のアクションスケールテンソルを返す．"""
        if self._action_scales is None:
            raise RuntimeError("Robot joints are not set up yet. Call setup_dofs() after scene.build().")
        return self._action_scales

    @property
    def camera(self) -> Any | None:
        """録画用カメラオブジェクトを返す．未初期化時は None．"""
        return self._camera

    def is_recording(self) -> bool:
        """現在動画録画中かどうかを返す．"""
        return self._is_recording

    def start_recording(self, filename: str | Path, fps: int | None = None) -> None:
        """カメラビューの動画録画を開始する．

        Parameters
        ----------
        filename : str or Path
            保存先動画ファイルのパス（例: logs/eval_video.mp4）．
        fps : int, optional
            録画フレームレート．None の場合は 1.0 / self.dt を自動適用する．

        Raises
        ------
        RuntimeError
            カメラが初期化されていない場合（record=True で初期化されていない場合）．
        """
        if self._camera is None:
            raise RuntimeError("Camera is not initialized. Ensure 'record=True' is passed when instantiating UnitreeG1.")
        filepath = Path(filename)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        record_fps = fps if fps is not None else round(1.0 / self.dt)
        self._camera.start_recording(save_to_filename=str(filepath), fps=record_fps)
        self._is_recording = True

    def stop_recording(self) -> None:
        """カメラ動画録画を停止し，ファイルを確定保存する．"""
        if self._camera is not None and self._is_recording:
            self._camera.stop_recording()
            self._is_recording = False

    def render_camera(self) -> None:
        """録画中であればカメラの 1 フレームを描画して動画ストリームへ書き込む．"""
        if self._is_recording and self._camera is not None:
            self._camera.render()

    def set_fixed_command(
        self, command: list[float] | tuple[float, float, float] | torch.Tensor | None
    ) -> None:
        """評価時などに全環境の速度コマンド [vx, vy, wz] を固定し，観測履歴を即時同期する．

        Parameters
        ----------
        command : list of float, tuple of float, torch.Tensor, or None
            固定する目標速度コマンド [vx, vy, wz]．None を指定すると固定を解除する．
        """
        if command is None:
            self._fixed_command = None
            return

        if isinstance(command, torch.Tensor):
            cmd_tensor = command.to(device=self.device, dtype=torch.float32).view(3)
        else:
            cmd_tensor = torch.tensor(list(command), device=self.device, dtype=torch.float32).view(3)

        self._fixed_command = cmd_tensor
        if not self._eval_push_override:
            self.enable_push = False

        if self._is_env_mode:
            all_envs = torch.arange(self.num_envs, device=self.device)
            self._resample_commands(all_envs)
            self.gait_phase = torch.where(
                self.is_standing,
                torch.zeros_like(self.gait_phase),
                self.gait_phase,
            )
            single_obs = self._compute_single_obs()
            for h in range(self.history_len):
                self.obs_history_buf[:, h, :] = single_obs

    def _compute_deep_min_pitch(self, heights: torch.Tensor) -> torch.Tensor:
        """深しゃがみ域および片膝立ち域で要求する区分線形最小前傾ピッチ角 [rad] を返す．"""
        if not (self.enable_height_cmd and self.walk_min_height > self.height_cmd_range[0] + 1e-4):
            return torch.zeros_like(heights)
        if self.kneel_enabled and self.kneel_threshold_height > self.height_cmd_range[0] + 1e-4:
            # 1) 通常しゃがみ域: walk_min_height -> kneel_threshold_height を 0 -> deep_min_pitch
            squat_span = max(1e-3, self.walk_min_height - self.kneel_threshold_height)
            squat_alpha = torch.clamp((self.walk_min_height - heights) / squat_span, 0.0, 1.0)
            p_squat = self.deep_min_pitch * squat_alpha

            # 2) 片膝遷移帯: kneel_threshold_height -> kneel_pitch_blend_height を deep_min_pitch -> kneel_min_pitch_start
            blend_h = min(self.kneel_threshold_height - 1e-3, self.kneel_pitch_blend_height)
            blend_span = max(1e-3, self.kneel_threshold_height - blend_h)
            blend_alpha = torch.clamp((self.kneel_threshold_height - heights) / blend_span, 0.0, 1.0)
            p_blend = self.deep_min_pitch + (self.kneel_min_pitch_start - self.deep_min_pitch) * blend_alpha

            # 3) 片膝深降下域: kneel_pitch_blend_height -> height_min を kneel_min_pitch_start -> kneel_min_pitch_end
            low_span = max(1e-3, blend_h - self.height_cmd_range[0])
            low_alpha = torch.clamp((blend_h - heights) / low_span, 0.0, 1.0)
            p_low = self.kneel_min_pitch_start + (self.kneel_min_pitch_end - self.kneel_min_pitch_start) * low_alpha

            return torch.where(
                heights >= self.kneel_threshold_height,
                p_squat,
                torch.where(heights >= blend_h, p_blend, p_low),
            )

        deep_alpha = torch.clamp(
            (self.walk_min_height - heights) / max(1e-3, self.walk_min_height - self.height_cmd_range[0]),
            0.0,
            1.0,
        )
        return self.deep_min_pitch * deep_alpha

    def _get_is_kneel_mask(self) -> torch.Tensor:
        """現在片膝立ちモード（閾値未満またはヒステリシス保持中）の環境ブールマスクを返す．"""
        if not (self.enable_height_cmd and self.kneel_enabled):
            return torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        return (self.height_commands < self.kneel_threshold_height) | self._is_kneeling_latched

    def _update_kneel_latch_and_side(
        self, env_ids: torch.Tensor, allow_feet_tiebreak: bool = True
    ) -> None:
        """片膝立ち突入／離脱ヒステリシスおよび支持脚側（kneel_side）のラッチを更新する．"""
        if env_ids.numel() == 0:
            return
        if not (self.enable_height_cmd and self.kneel_enabled):
            self._is_kneeling_latched[env_ids] = False
            self.kneel_side[env_ids] = 1.0
            return

        h = self.height_commands[env_ids]
        prev_latched = self._is_kneeling_latched[env_ids]
        exit_h = self.kneel_threshold_height + max(0.0, self.kneel_exit_hysteresis)
        new_latched = (h < self.kneel_threshold_height) | (prev_latched & (h < exit_h))
        newly_entering = new_latched & (~prev_latched)
        if bool(newly_entering.any()):
            n = int(env_ids.numel())
            if self.enable_push and self._fixed_height is None:
                rand_side = torch.where(
                    torch.rand(n, device=self.device) > 0.5,
                    torch.ones(n, device=self.device, dtype=torch.float32),
                    -torch.ones(n, device=self.device, dtype=torch.float32),
                )
            else:
                rand_side = torch.ones(n, device=self.device, dtype=torch.float32)

            if allow_feet_tiebreak and hasattr(self, "feet_pos") and self.feet_pos.numel() > 0:
                feet_diff_x = quat_rotate_inverse(
                    self.base_quat[env_ids],
                    self.feet_pos[env_ids, 0, :] - self.feet_pos[env_ids, 1, :],
                )[:, 0]
                chosen_side = torch.where(
                    feet_diff_x > 0.03,
                    torch.ones_like(rand_side),
                    torch.where(feet_diff_x < -0.03, -torch.ones_like(rand_side), rand_side),
                )
            else:
                chosen_side = rand_side
            self.kneel_side[env_ids] = torch.where(newly_entering, chosen_side, self.kneel_side[env_ids])

        self._is_kneeling_latched[env_ids] = new_latched

    def _compute_kneel_target_dof_pos(
        self,
        heights: torch.Tensor | None = None,
        pitches: torch.Tensor | None = None,
        kneel_side: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """全環境一括で片膝立ち IK 参照目標関節角 [num_envs, num_dofs] を返す．"""
        base = self.default_dof_pos.unsqueeze(0).expand(self.num_envs, -1).clone()
        if not self._kneel_leg_dof_map or len(self._kneel_leg_dof_map) < len(_DEFAULT_KNEEL_LEG_JOINTS):
            return base

        h_in = self.height_commands if heights is None else heights
        p_in = (
            self.pitch_commands
            if (pitches is None and self.enable_pitch_cmd)
            else (torch.zeros_like(h_in) if pitches is None else pitches)
        )
        side_in = self.kneel_side if kneel_side is None else kneel_side
        angles = _solve_g1_kneel_leg_angles(
            heights=h_in,
            pitches=p_in,
            kneel_side=side_in,
            kneel_threshold_height=self.kneel_threshold_height,
            height_min=self.height_cmd_range[0],
            knee_height_offset=self.kneel_knee_height_offset,
        )
        for jname, jidx in self._kneel_leg_dof_map.items():
            base[:, jidx] = angles[jname]

        if self._dof_soft_lower_limits is not None and self._dof_soft_upper_limits is not None:
            base = torch.clamp(
                base,
                min=self._dof_soft_lower_limits.unsqueeze(0),
                max=self._dof_soft_upper_limits.unsqueeze(0),
            )
        elif self._dof_lower_limits is not None and self._dof_upper_limits is not None:
            base = torch.clamp(
                base,
                min=self._dof_lower_limits.unsqueeze(0),
                max=self._dof_upper_limits.unsqueeze(0),
            )
        return base

    def _compute_active_ref_dof_pos(self) -> torch.Tensor:
        """現在の環境モード（通常/しゃがみ: default_dof_pos，片膝立ち: IK 参照角）の基準関節角を返す．"""
        default_full = self.default_dof_pos.unsqueeze(0).expand(self.num_envs, -1)
        is_kneel = self._get_is_kneel_mask()
        if not bool(is_kneel.any()):
            return default_full
        kneel_full = self._compute_kneel_target_dof_pos()
        return torch.where(is_kneel.unsqueeze(1), kneel_full, default_full)

    def set_fixed_height(self, height: float | None) -> None:
        """評価時などに全環境の目標ベース高さ [m] を固定し，観測履歴を即時同期する．"""
        if height is None:
            self._fixed_height = None
            return

        self._fixed_height = float(height)
        if not self._eval_push_override:
            self.enable_push = False

        if self._is_env_mode:
            all_envs = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
            self.height_commands.fill_(self._fixed_height)
            self._update_kneel_latch_and_side(all_envs, allow_feet_tiebreak=False)
            if self.enable_height_cmd and self._fixed_height < self.walk_min_height - 1e-4:
                self.commands.zero_()
                self.is_standing.fill_(True)
                self.gait_phase.zero_()
            elif self._fixed_command is not None:
                self.commands[:] = self._fixed_command.unsqueeze(0)
                cmd_norm = float(torch.norm(self._fixed_command).item())
                self.is_standing.fill_(cmd_norm < 1e-3)
            if self.enable_pitch_cmd and self._fixed_pitch is None:
                min_req_pitch = self._compute_deep_min_pitch(self.height_commands)
                self.pitch_commands = torch.clamp(
                    min_req_pitch,
                    min=self.pitch_cmd_range[0],
                    max=self.pitch_cmd_range[1],
                )
            single_obs = self._compute_single_obs()
            for h in range(self.history_len):
                self.obs_history_buf[:, h, :] = single_obs

    def set_fixed_pitch(self, pitch: float | None) -> None:
        """評価時などに全環境の目標骨盤ピッチ角 [rad] を固定し，観測履歴を即時同期する．"""
        if pitch is None:
            self._fixed_pitch = None
            return

        clamped_pitch = min(self.pitch_cmd_range[1], max(self.pitch_cmd_range[0], float(pitch)))
        self._fixed_pitch = clamped_pitch
        if not self._eval_push_override:
            self.enable_push = False

        if self._is_env_mode:
            self.pitch_commands.fill_(clamped_pitch)
            single_obs = self._compute_single_obs()
            for h in range(self.history_len):
                self.obs_history_buf[:, h, :] = single_obs

    def set_fixed_upper_arms(
        self,
        upper_arms: list[float] | tuple[float, ...] | torch.Tensor | None,
    ) -> None:
        """評価時などに上肢関節の固定目標角 [rad] を設定する．"""
        if upper_arms is None:
            self._fixed_upper_arm_targets = None
            return

        n_arms = len(self._arm_indices)
        if isinstance(upper_arms, torch.Tensor):
            arm_tensor = upper_arms.to(device=self.device, dtype=torch.float32).reshape(-1)
        else:
            arm_tensor = torch.tensor(list(upper_arms), device=self.device, dtype=torch.float32).reshape(-1)
        if arm_tensor.numel() != n_arms:
            raise ValueError(f"Expected {n_arms} upper arm angles, got {arm_tensor.numel()}.")

        self._fixed_upper_arm_targets = arm_tensor
        if self._is_env_mode and n_arms > 0:
            self.upper_arm_targets[:] = arm_tensor.unsqueeze(0)
            self.upper_arm_cmd[:] = arm_tensor.unsqueeze(0)

    def enable_eval_push(self, max_vel_xy: float = 0.35, interval_s: float = 3.0) -> None:
        """評価時に周期的なインパルス外乱プッシュを強制有効化する．

        Parameters
        ----------
        max_vel_xy : float, optional
            印加する水平並進速度摂動の最大振幅 [m/s]．既定値は 0.35．
        interval_s : float, optional
            プッシュを印加する周期 [s]．既定値は 3.0．
        """
        self._eval_push_override = True
        self.enable_push = True
        self.push_robots = True
        self.max_push_vel_xy = float(max_vel_xy)
        self.push_interval_s = float(interval_s)
        self.push_interval_steps = max(1, round(self.push_interval_s / self.dt))

    def setup_dofs(self, device: str | torch.device | None = None) -> None:
        """Scene ビルド後に関節マッピング，PD ゲイン，トルク上限，部位別アクションスケール，初期姿勢を設定する．"""
        if device is None:
            target_device = torch.device(
                gs.device if hasattr(gs, "device") and gs.device is not None else ("cuda:0" if torch.cuda.is_available() else "cpu")
            )
        else:
            target_device = torch.device(device)

        if not hasattr(self._entity, "joints") or len(self._entity.joints) <= 1:
            raise RuntimeError("Entity joints not available. Ensure scene.build() has been called.")

        revolute_joints = self._entity.joints[1:]
        entity_joint_names = [j.name for j in revolute_joints]

        if self._joint_names and entity_joint_names != self._joint_names:
            motor_dofs = []
            for name in self._joint_names:
                matched_joints = [
                    (idx, j) for idx, j in enumerate(revolute_joints) if j.name == name
                ]
                if not matched_joints:
                    raise RuntimeError(f"Joint '{name}' defined in config was not found in robot entity.")
                idx, j = matched_joints[0]
                dofs_local = getattr(j, "dofs_idx_local", None)
                motor_dofs.append(int(dofs_local[0]) if dofs_local else idx + 6)
            self._motor_dofs = motor_dofs
        else:
            self._motor_dofs = [
                int(j.dofs_idx_local[0]) if getattr(j, "dofs_idx_local", None) else idx + 6
                for idx, j in enumerate(revolute_joints)
            ]

        left_link_name = self._cfg.get("left_foot_link_name", "left_ankle_roll_link")
        right_link_name = self._cfg.get("right_foot_link_name", "right_ankle_roll_link")
        left_knee_name = self._cfg.get("left_knee_link_name", "left_knee_link")
        right_knee_name = self._cfg.get("right_knee_link_name", "right_knee_link")
        left_hip_yaw_name = self._cfg.get("left_hip_yaw_link_name", "left_hip_yaw_link")
        right_hip_yaw_name = self._cfg.get("right_hip_yaw_link_name", "right_hip_yaw_link")
        torso_link_name = self._cfg.get("torso_link_name", "torso_link")
        for idx, link in enumerate(self._entity.links):
            if link.name == left_link_name:
                self._left_foot_idx = idx
            elif link.name == right_link_name:
                self._right_foot_idx = idx
            elif link.name == left_knee_name:
                self._left_knee_idx = idx
            elif link.name == right_knee_name:
                self._right_knee_idx = idx
            elif link.name == left_hip_yaw_name:
                self._left_hip_yaw_idx = idx
            elif link.name == right_hip_yaw_name:
                self._right_hip_yaw_idx = idx
            elif link.name == torso_link_name:
                self._torso_idx = idx
        if self._torso_idx < 0:
            for idx, link in enumerate(self._entity.links):
                if link.name in ("torso_link", "waist_yaw_link"):
                    self._torso_idx = idx
                    break

        kp_dict = self._cfg.get("joint_kp", {})
        kd_dict = self._cfg.get("joint_kd", {})
        effort_dict = self._cfg.get("joint_effort_limit", {})
        scale_dict = self._cfg.get("joint_action_scales", {})

        default_kp = float(self._cfg.get("default_kp", 100.0))
        default_kd = float(self._cfg.get("default_kd", 2.0))
        default_effort = float(self._cfg.get("default_effort_limit", 60.0))
        default_scale = float(self._cfg.get("default_action_scale", self._action_scale))

        self._base_kp = self._resolve_joint_param_tensor(kp_dict, default_kp, target_device)
        self._base_kd = self._resolve_joint_param_tensor(kd_dict, default_kd, target_device)
        self._effort_limit = self._resolve_joint_param_tensor(effort_dict, default_effort, target_device)
        self._action_scales = self._resolve_joint_param_tensor(scale_dict, default_scale, target_device)

        kp_init = (
            self._base_kp.unsqueeze(0).expand(self.num_envs, -1).contiguous()
            if self._batched_physics_info
            else self._base_kp
        )
        kd_init = (
            self._base_kd.unsqueeze(0).expand(self.num_envs, -1).contiguous()
            if self._batched_physics_info
            else self._base_kd
        )
        self._entity.set_dofs_kp(kp_init, dofs_idx_local=self._motor_dofs)
        self._entity.set_dofs_kv(kd_init, dofs_idx_local=self._motor_dofs)
        if hasattr(self._entity, "set_dofs_force_range"):
            eff_init = (
                self._effort_limit.unsqueeze(0).expand(self.num_envs, -1).contiguous()
                if self._batched_physics_info
                else self._effort_limit
            )
            self._entity.set_dofs_force_range(
                -eff_init,
                eff_init,
                dofs_idx_local=self._motor_dofs,
            )

        # DR 用のベースライン物理パラメータ（armature, damping, limb mass/CoM）を退避
        if hasattr(self._entity, "get_dofs_armature"):
            raw_arm = self._entity.get_dofs_armature(dofs_idx_local=self._motor_dofs)
            arm_t = torch.as_tensor(raw_arm, device=target_device, dtype=torch.float32)
            self._base_armature = (arm_t[0] if arm_t.ndim >= 2 else arm_t).reshape(-1).clone()
        if hasattr(self._entity, "get_dofs_damping"):
            raw_damp = self._entity.get_dofs_damping(dofs_idx_local=self._motor_dofs)
            damp_t = torch.as_tensor(raw_damp, device=target_device, dtype=torch.float32)
            self._base_damping = (damp_t[0] if damp_t.ndim >= 2 else damp_t).reshape(-1).clone()
        if hasattr(self._entity, "get_dofs_frictionloss"):
            raw_fl = self._entity.get_dofs_frictionloss(dofs_idx_local=self._motor_dofs)
            fl_t = torch.as_tensor(raw_fl, device=target_device, dtype=torch.float32)
            self._base_frictionloss = (fl_t[0] if fl_t.ndim >= 2 else fl_t).reshape(-1).clone()

        mass_links = [0]
        if self._torso_idx > 0:
            mass_links.append(self._torso_idx)
        self._dr_mass_link_ids = mass_links
        if hasattr(self._entity, "get_links_mass"):
            raw_mass = self._entity.get_links_mass(links_idx_local=mass_links)
            mass_t = torch.as_tensor(raw_mass, device=target_device, dtype=torch.float32)
            self._base_link_mass = (mass_t[0] if mass_t.ndim >= 2 else mass_t).reshape(-1).clone()
        if hasattr(self._entity, "get_links_COM"):
            raw_com = self._entity.get_links_COM(links_idx_local=mass_links)
            com_t = torch.as_tensor(raw_com, device=target_device, dtype=torch.float32)
            self._base_link_com = (com_t[0] if com_t.ndim >= 3 else com_t).reshape(len(mass_links), 3).clone()

        # 左右エンドエフェクタ（手先リンク）の質量 DR 対象解決
        link_name_to_idx = {link.name: idx for idx, link in enumerate(self._entity.links)}
        wrist_links: list[int] = []
        for candidates in (
            ("left_wrist_yaw_link", "left_wrist_pitch_link", "left_wrist_roll_link", "left_wrist_roll_rubber_hand", "left_rubber_hand"),
            ("right_wrist_yaw_link", "right_wrist_pitch_link", "right_wrist_roll_link", "right_wrist_roll_rubber_hand", "right_rubber_hand"),
        ):
            for cname in candidates:
                if cname in link_name_to_idx:
                    wrist_links.append(int(link_name_to_idx[cname]))
                    break
        self._dr_wrist_link_ids = wrist_links
        if wrist_links and hasattr(self._entity, "get_links_mass"):
            raw_wmass = self._entity.get_links_mass(links_idx_local=wrist_links)
            wmass_t = torch.as_tensor(raw_wmass, device=target_device, dtype=torch.float32)
            self._base_wrist_mass = (wmass_t[0] if wmass_t.ndim >= 2 else wmass_t).reshape(-1).clone()

        # 上半身（肩ロール/ヨー・肘・手首・腰）維持対象および肩ピッチスイングインデックスの事前解決
        upper_static_keys = ("shoulder_roll", "shoulder_yaw", "elbow", "wrist", "waist")
        self._arm_static_indices = [
            idx for idx, name in enumerate(self._joint_names) if any(k in name for k in upper_static_keys)
        ]
        self._arm_static_idx_tensor = (
            torch.tensor(self._arm_static_indices, device=target_device, dtype=torch.long)
            if self._arm_static_indices
            else None
        )
        self._left_sh_pitch_idx = (
            self._joint_names.index("left_shoulder_pitch_joint")
            if "left_shoulder_pitch_joint" in self._joint_names
            else -1
        )
        self._right_sh_pitch_idx = (
            self._joint_names.index("right_shoulder_pitch_joint")
            if "right_shoulder_pitch_joint" in self._joint_names
            else -1
        )

        # 関節可動域およびソフトリミット（可動域 90%）の取得（複数環境 2D 返却に対応）
        if hasattr(self._entity, "get_dofs_limit"):
            try:
                raw_low, raw_high = self._entity.get_dofs_limit(dofs_idx_local=self._motor_dofs)
                raw_low_t = torch.as_tensor(raw_low, device=target_device, dtype=torch.float32)
                raw_high_t = torch.as_tensor(raw_high, device=target_device, dtype=torch.float32)
                low_t = (raw_low_t[0] if raw_low_t.ndim >= 2 else raw_low_t).reshape(-1)
                high_t = (raw_high_t[0] if raw_high_t.ndim >= 2 else raw_high_t).reshape(-1)
                if low_t.numel() == len(self._motor_dofs) and high_t.numel() == len(self._motor_dofs):
                    self._dof_lower_limits = low_t
                    self._dof_upper_limits = high_t
                    mid = 0.5 * (low_t + high_t)
                    half_span = 0.5 * (high_t - low_t)
                    self._dof_soft_lower_limits = mid - 0.9 * half_span
                    self._dof_soft_upper_limits = mid + 0.9 * half_span
            except Exception:
                pass

        # 速度領域別ガウス姿勢許容標準偏差テンソル（Unitree-R1-Flat 準拠）
        rw = getattr(self, "reward_weights", {})
        self._pose_std_standing = self._resolve_joint_param_tensor(rw.get("pose_std_standing", 0.05), 0.05, target_device)
        self._pose_std_walking = self._resolve_joint_param_tensor(rw.get("pose_std_walking", 0.15), 0.15, target_device)
        self._pose_std_running = self._resolve_joint_param_tensor(rw.get("pose_std_running", 0.25), 0.25, target_device)

        default_angles_dict = self._cfg.get("default_joint_angles", {})
        default_angles_list = [float(default_angles_dict.get(name, 0.0)) for name in self._joint_names]
        self._default_dof_pos = torch.tensor(default_angles_list, device=target_device, dtype=torch.float32)

        # 単一ロボット制御モードでの録画カメラ追従・ビューア初期配置（scene.build() 後のみ有効）
        if not self._is_env_mode:
            if self._camera is not None:
                self._camera.follow_entity(self._entity)
            if self.show_viewer:
                self._place_viewer_camera()

        self._is_setup = True

    def _resolve_joint_param_tensor(
        self,
        param_spec: dict[str, float] | float | int,
        default_val: float,
        device: torch.device,
    ) -> torch.Tensor:
        """部位名部分一致（長いキー優先）またはスカラー指定から全関節用 1D テンソルを生成する．"""
        if not isinstance(param_spec, dict):
            scalar = float(param_spec)
            return torch.full((len(self._joint_names),), scalar, device=device, dtype=torch.float32)

        sorted_items = sorted(param_spec.items(), key=lambda kv: len(kv[0]), reverse=True)
        values = []
        for name in self._joint_names:
            matched = float(default_val)
            for group, val in sorted_items:
                if group in name:
                    matched = float(val)
                    break
            values.append(matched)
        return torch.tensor(values, device=device, dtype=torch.float32)

    def _get_curriculum_progress(self, iters: int) -> float:
        """現在のカリキュラム進捗率 [0, 1] を返す（performance_gated 時は性能ゲート水準を使用）．"""
        if self.curriculum_mode == "performance_gated":
            return float(min(1.0, max(0.0, self._curriculum_level)))
        iter_est = float(self.common_step_counter) / 24.0
        return float(min(1.0, max(0.0, iter_est / float(max(1, iters)))))

    def _get_dr_curriculum_scale(self) -> float:
        """外力レンチ・手先付加質量 DR の段階導入倍率 [0, 1] を返す．"""
        if self.curriculum_mode != "performance_gated":
            return 1.0
        return float(
            min(
                1.0,
                max(
                    0.0,
                    (self._curriculum_level - self.curriculum_dr_delay) / max(1e-3, 1.0 - self.curriculum_dr_delay),
                ),
            )
        )

    def _apply_domain_randomization(self, env_ids: torch.Tensor | None = None) -> None:
        """摩擦・PD ゲイン・イナーシャ・胴体質量/CoM・制御遅延を環境別に独立ランダマイズする．"""
        if not self._is_env_mode or not self.enable_push or (self._fixed_command is not None and not self._eval_push_override):
            return

        target_envs = (
            torch.arange(self.num_envs, device=self.device, dtype=torch.long)
            if env_ids is None
            else env_ids.to(device=self.device, dtype=torch.long)
        )
        n = int(target_envs.numel())
        if n == 0:
            return
        use_per_env = self._batched_physics_info

        # 1. 地面・足底摩擦係数（環境独立 set_friction_ratio 優先，非対応時のみ一括フォールバック）
        if self.randomize_friction:
            low_f, high_f = self.friction_range
            sampled_mu = low_f + torch.rand(n, 1, device=self.device, dtype=torch.float32) * (high_f - low_f)
            if use_per_env and hasattr(self._entity, "set_friction_ratio"):
                n_links = int(getattr(self._entity, "n_links", 1))
                try:
                    self._entity.set_friction_ratio(
                        sampled_mu.expand(n, n_links).contiguous(),
                        envs_idx=target_envs,
                    )
                    self._current_friction[target_envs] = sampled_mu
                except Exception:
                    pass
            elif hasattr(self._entity, "set_friction"):
                scalar_mu = float(sampled_mu[0, 0].item())
                try:
                    self._entity.set_friction(scalar_mu)
                    self._current_friction[target_envs] = scalar_mu
                except Exception:
                    pass

        # 2. 環境独立 PD ゲイン（Kp / Kd）
        if self.randomize_pd_gains and self._base_kp is not None and self._base_kd is not None:
            low_kp, high_kp = self.kp_range
            low_kd, high_kd = self.kd_range
            kp_scale = low_kp + torch.rand(n, self.num_dofs, device=self.device, dtype=torch.float32) * (
                high_kp - low_kp
            )
            kd_scale = low_kd + torch.rand(n, self.num_dofs, device=self.device, dtype=torch.float32) * (
                high_kd - low_kd
            )
            kp_vals = self._base_kp.unsqueeze(0) * kp_scale
            kd_vals = self._base_kd.unsqueeze(0) * kd_scale
            self._current_kp[target_envs] = kp_vals
            self._current_kd[target_envs] = kd_vals
            if use_per_env:
                self._entity.set_dofs_kp(kp_vals, dofs_idx_local=self._motor_dofs, envs_idx=target_envs)
                self._entity.set_dofs_kv(kd_vals, dofs_idx_local=self._motor_dofs, envs_idx=target_envs)
            else:
                self._entity.set_dofs_kp(kp_vals[0], dofs_idx_local=self._motor_dofs)
                self._entity.set_dofs_kv(kd_vals[0], dofs_idx_local=self._motor_dofs)

        # 3. 環境独立 関節アーマチュア（反射イナーシャ）と粘性ダンピング（積分発散防止用の安全下限付き）
        if (
            self.randomize_armature
            and self._base_armature is not None
            and hasattr(self._entity, "set_dofs_armature")
        ):
            low_a, high_a = self.armature_scale_range
            a_scale = low_a + torch.rand(n, self.num_dofs, device=self.device, dtype=torch.float32) * (high_a - low_a)
            arm_vals = torch.clamp(self._base_armature.unsqueeze(0) * a_scale, min=self.min_armature)
            if use_per_env:
                self._entity.set_dofs_armature(arm_vals, dofs_idx_local=self._motor_dofs, envs_idx=target_envs)
            else:
                self._entity.set_dofs_armature(arm_vals[0], dofs_idx_local=self._motor_dofs)

        if (
            self.randomize_damping
            and self._base_damping is not None
            and hasattr(self._entity, "set_dofs_damping")
        ):
            low_d, high_d = self.damping_scale_range
            d_scale = low_d + torch.rand(n, self.num_dofs, device=self.device, dtype=torch.float32) * (high_d - low_d)
            damp_vals = torch.clamp(self._base_damping.unsqueeze(0) * d_scale, min=self.min_damping)
            if use_per_env:
                self._entity.set_dofs_damping(damp_vals, dofs_idx_local=self._motor_dofs, envs_idx=target_envs)
            else:
                self._entity.set_dofs_damping(damp_vals[0], dofs_idx_local=self._motor_dofs)

        if (
            self.randomize_frictionloss
            and self._base_frictionloss is not None
            and hasattr(self._entity, "set_dofs_frictionloss")
        ):
            low_fl, high_fl = self.frictionloss_scale_range
            fl_scale = low_fl + torch.rand(n, self.num_dofs, device=self.device, dtype=torch.float32) * (
                high_fl - low_fl
            )
            fl_vals = torch.clamp(self._base_frictionloss.unsqueeze(0) * fl_scale, min=0.0)
            if use_per_env:
                self._entity.set_dofs_frictionloss(fl_vals, dofs_idx_local=self._motor_dofs, envs_idx=target_envs)
            else:
                self._entity.set_dofs_frictionloss(fl_vals[0], dofs_idx_local=self._motor_dofs)

        # 4. 骨盤・体幹の質量および CoM 変位ランダム化（Batched Links Info 有効時）
        if use_per_env and self._dr_mass_link_ids:
            n_links_dr = len(self._dr_mass_link_ids)
            if (
                self.randomize_base_mass
                and self._base_link_mass is not None
                and hasattr(self._entity, "set_links_mass")
            ):
                low_m, high_m = self.added_mass_range
                delta_m = low_m + torch.rand(n, n_links_dr, device=self.device, dtype=torch.float32) * (high_m - low_m)
                mass_vals = torch.clamp(self._base_link_mass.unsqueeze(0) + delta_m, min=0.5)
                actual_delta_m = mass_vals - self._base_link_mass.unsqueeze(0)
                self._entity.set_links_mass(
                    mass_vals,
                    links_idx_local=self._dr_mass_link_ids,
                    envs_idx=target_envs,
                )
                self._current_base_mass_delta[target_envs, 0] = actual_delta_m[:, 0]
                self._current_base_mass_delta[target_envs, 1] = actual_delta_m[:, 1] if n_links_dr >= 2 else 0.0
            else:
                self._current_base_mass_delta[target_envs] = 0.0
            if (
                self.randomize_com_displacement
                and self._base_link_com is not None
                and hasattr(self._entity, "set_links_COM")
            ):
                low_c, high_c = self.com_displacement_range
                delta_com = low_c + torch.rand(n, n_links_dr, 3, device=self.device, dtype=torch.float32) * (
                    high_c - low_c
                )
                com_vals = self._base_link_com.unsqueeze(0) + delta_com
                self._entity.set_links_COM(
                    com_vals,
                    links_idx_local=self._dr_mass_link_ids,
                    envs_idx=target_envs,
                )
                self._current_torso_com_delta[target_envs] = delta_com[:, -1, :]
            else:
                self._current_torso_com_delta[target_envs] = 0.0
        else:
            self._current_base_mass_delta[target_envs] = 0.0
            self._current_torso_com_delta[target_envs] = 0.0

        # 4b. 左右エンドエフェクタ（手先）の独立付加質量ランダム化（把持物・偏荷重模擬，DR カリキュラム連動）
        if (
            use_per_env
            and self.randomize_wrist_mass
            and self._dr_wrist_link_ids
            and self._base_wrist_mass is not None
            and hasattr(self._entity, "set_links_mass")
        ):
            n_wrist_dr = len(self._dr_wrist_link_ids)
            dr_scale = self._get_dr_curriculum_scale()
            if dr_scale <= 1e-6:
                delta_wm = torch.zeros(n, n_wrist_dr, device=self.device, dtype=torch.float32)
            else:
                low_wm, high_wm = self.wrist_added_mass_range
                delta_wm = (
                    low_wm + torch.rand(n, n_wrist_dr, device=self.device, dtype=torch.float32) * (high_wm - low_wm)
                ) * dr_scale
                if self.wrist_mass_nominal_prob > 0.0:
                    nom_wmask = torch.rand(n, 1, device=self.device) < self.wrist_mass_nominal_prob
                    delta_wm = torch.where(nom_wmask, torch.zeros_like(delta_wm), delta_wm)
            wmass_vals = torch.clamp(self._base_wrist_mass.unsqueeze(0) + delta_wm, min=0.05)
            actual_delta_wm = wmass_vals - self._base_wrist_mass.unsqueeze(0)
            self._entity.set_links_mass(
                wmass_vals,
                links_idx_local=self._dr_wrist_link_ids,
                envs_idx=target_envs,
            )
            self._current_wrist_mass_delta[target_envs, 0] = actual_delta_wm[:, 0]
            self._current_wrist_mass_delta[target_envs, 1] = actual_delta_wm[:, 1] if n_wrist_dr >= 2 else 0.0
        else:
            self._current_wrist_mass_delta[target_envs] = 0.0

        # 4c. 関節ゼロ点較正オフセット DR（SuperMimic Table A.3 準拠）
        if self.randomize_joint_offset:
            jo_scale = self._get_curriculum_progress(1) if self.curriculum_mode == "performance_gated" else 1.0
            if jo_scale <= 1e-6:
                self._joint_pos_offset[target_envs] = 0.0
            else:
                low_jo, high_jo = self.joint_offset_range
                self._joint_pos_offset[target_envs] = (
                    low_jo + torch.rand(n, self.num_dofs, device=self.device, dtype=torch.float32) * (high_jo - low_jo)
                ) * jo_scale
        else:
            self._joint_pos_offset[target_envs] = 0.0

        # 5. 環境別 制御遅延ステップ数 [0 .. max_delay_steps]
        if self.randomize_action_delay and self.max_delay_steps > 0:
            self._action_delay_steps[target_envs] = torch.randint(
                0, self.max_delay_steps + 1, (n,), device=self.device, dtype=torch.long
            )
        else:
            self._action_delay_steps[target_envs] = 0

    def _resample_external_wrench(self, env_ids: torch.Tensor) -> None:
        """持続外力レンチ（水平押引・鉛直荷重）および次回切替タイマーを再サンプルする．"""
        n = int(env_ids.numel())
        if n == 0:
            return
        if not (self.enable_push and self.randomize_external_wrench):
            self._ext_wrench_force[env_ids] = 0.0
            self._ext_wrench_timer[env_ids] = 0.0
            return
        dr_scale = self._get_dr_curriculum_scale()
        t_lo, t_hi = self.external_wrench_interval_range
        if dr_scale <= 1e-6:
            self._ext_wrench_force[env_ids] = 0.0
            self._ext_wrench_timer[env_ids] = t_lo + torch.rand(n, device=self.device, dtype=torch.float32) * max(
                0.0, t_hi - t_lo
            )
            return
        fx_lo, fx_hi = self.external_wrench_force_xy
        fz_lo, fz_hi = self.external_wrench_force_z
        f_xy = fx_lo + torch.rand(n, 2, device=self.device, dtype=torch.float32) * (fx_hi - fx_lo)
        f_z = fz_lo + torch.rand(n, 1, device=self.device, dtype=torch.float32) * (fz_hi - fz_lo)
        forces = torch.cat([f_xy, f_z], dim=-1) * dr_scale
        if self.external_wrench_zero_prob > 0.0:
            zero_mask = torch.rand(n, 1, device=self.device) < self.external_wrench_zero_prob
            forces = torch.where(zero_mask, torch.zeros_like(forces), forces)
        self._ext_wrench_force[env_ids, 0, :] = forces
        self._ext_wrench_timer[env_ids] = t_lo + torch.rand(n, device=self.device, dtype=torch.float32) * max(
            0.0, t_hi - t_lo
        )

    def _push_robots(self, env_ids: torch.Tensor | None = None) -> bool:
        """指定環境または全環境のベース水平並進速度へランダムなインパルス外乱を印加する．"""
        if not self.push_robots or not self.enable_push or (self._fixed_command is not None and not self._eval_push_override):
            return False

        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        if env_ids.numel() == 0:
            return False

        push_scale = (0.5 + 0.5 * self._curriculum_level) if self.curriculum_mode == "performance_gated" else 1.0
        delta_vel_xy = (
            torch.rand(env_ids.numel(), 2, device=self.device, dtype=torch.float32) * 2.0 - 1.0
        ) * (self.max_push_vel_xy * push_scale)
        base_vel_xy = torch.nan_to_num(self.base_lin_vel[env_ids, :2], nan=0.0, posinf=0.0, neginf=0.0)
        new_vel_xy = torch.clamp(
            base_vel_xy + delta_vel_xy,
            min=-_MAX_SAFE_PUSH_VEL_XY,
            max=_MAX_SAFE_PUSH_VEL_XY,
        )
        self._entity.set_dofs_velocity(new_vel_xy, dofs_idx_local=[0, 1], envs_idx=env_ids)
        self.base_lin_vel[env_ids, :2] = new_vel_xy
        self.push_recovery_timer[env_ids] = self.push_recovery_duration
        self.push_vis_timer[env_ids] = 0.6
        self.last_push_vel[env_ids] = delta_vel_xy
        return True

    def _place_viewer_camera(self) -> None:
        """初期スポーン位置に基づいてビューアカメラを対象ロボット近傍に配置する．"""
        if not self.show_viewer or self._scene is None:
            return
        viewer = getattr(self._scene, "viewer", None)
        if viewer is None:
            return

        target_env = self.camera_env_idx
        envs_offset = np.zeros(3, dtype=np.float64)
        if hasattr(self._scene, "envs_offset") and self._scene.envs_offset is not None:
            if target_env < len(self._scene.envs_offset):
                envs_offset = np.asarray(self._scene.envs_offset[target_env], dtype=np.float64)

        base_pos_buf = getattr(self, "base_pos", None)
        if isinstance(base_pos_buf, torch.Tensor) and target_env < base_pos_buf.shape[0]:
            base_p = base_pos_buf[target_env].detach().cpu().numpy()
        elif getattr(self, "_entity", None) is not None and hasattr(self._entity, "get_pos"):
            ent_p = self._entity.get_pos()
            base_p = ent_p[target_env].detach().cpu().numpy() if ent_p.ndim == 2 else ent_p.detach().cpu().numpy()
        else:
            base_p = np.asarray(self._spawn_pos, dtype=np.float64)

        robot_world_pos = base_p + envs_offset
        lookat = robot_world_pos + np.array([0.0, 0.0, -0.12], dtype=np.float64)
        pos = lookat + np.array([3.0, -3.0, 1.2], dtype=np.float64)

        viewer.set_camera_pose(pos=pos, lookat=lookat)

        # マウス回転・ズームの中心（Trackball の target）もロボット位置に更新
        pyrender_viewer = getattr(viewer, "_pyrender_viewer", None)
        if pyrender_viewer is not None:
            trackball = getattr(pyrender_viewer, "_trackball", None)
            if trackball is not None:
                if hasattr(trackball, "_target"):
                    trackball._target = np.asarray(lookat, dtype=np.float64)
                if hasattr(trackball, "_n_target"):
                    trackball._n_target = np.asarray(lookat, dtype=np.float64)

    def _draw_eval_debug_vectors(self) -> None:
        """評価時に目標速度・実測速度・接地反力・外乱ベクトルを 3D 矢印で可視化する．"""
        if not self._is_env_mode:
            return

        self._scene.clear_debug_objects()

        target_env = self.camera_env_idx
        envs_offset = np.zeros(3, dtype=np.float64)
        if hasattr(self._scene, "envs_offset") and self._scene.envs_offset is not None:
            if target_env < len(self._scene.envs_offset):
                envs_offset = np.asarray(self._scene.envs_offset[target_env], dtype=np.float64)
        ox, oy, oz = float(envs_offset[0]), float(envs_offset[1]), float(envs_offset[2])

        base_pos0 = self._entity.get_pos()[target_env]
        base_quat0 = self._entity.get_quat()[target_env : target_env + 1]
        base_vel0 = self._entity.get_vel()[target_env]
        links_pos0 = self._entity.get_links_pos()[target_env]
        contact_forces0 = self._entity.get_links_net_contact_force()[target_env]

        yaw0 = float(quat_to_rpy(base_quat0)[0, 2].item())
        cos_y = math.cos(yaw0)
        sin_y = math.sin(yaw0)

        # 1. 目標速度ベクトル（緑）: ボディ局所コマンド [vx*, vy*] をワールド座標へ変換
        cmd0 = self.commands[target_env]
        cmd_vx_w = cos_y * float(cmd0[0].item()) - sin_y * float(cmd0[1].item())
        cmd_vy_w = sin_y * float(cmd0[0].item()) + cos_y * float(cmd0[1].item())
        vel_scale = 0.8
        target_vec = (cmd_vx_w * vel_scale, cmd_vy_w * vel_scale, 0.0)
        if math.hypot(target_vec[0], target_vec[1]) > 0.02:
            origin_t = (
                float(base_pos0[0].item()) + ox,
                float(base_pos0[1].item()) + oy,
                float(base_pos0[2].item()) + 0.52 + oz,
            )
            self._scene.draw_debug_arrow(pos=origin_t, vec=target_vec, radius=0.015, color=(0.1, 0.95, 0.2, 0.95))

        # 旋回指令がある場合は骨盤前縁に接線方向矢印を描画（黄緑）
        cmd_wz = float(cmd0[2].item())
        if abs(cmd_wz) > 0.05:
            turn_origin = (
                float(base_pos0[0].item()) + 0.18 * cos_y + ox,
                float(base_pos0[1].item()) + 0.18 * sin_y + oy,
                float(base_pos0[2].item()) + 0.12 + oz,
            )
            turn_vec = (-sin_y * cmd_wz * 0.5, cos_y * cmd_wz * 0.5, 0.0)
            self._scene.draw_debug_arrow(pos=turn_origin, vec=turn_vec, radius=0.012, color=(0.6, 1.0, 0.1, 0.95))

        # 2. 実測速度ベクトル（シアン/青）
        meas_vec = (float(base_vel0[0].item()) * vel_scale, float(base_vel0[1].item()) * vel_scale, 0.0)
        if math.hypot(meas_vec[0], meas_vec[1]) > 0.02:
            origin_m = (
                float(base_pos0[0].item()) + ox,
                float(base_pos0[1].item()) + oy,
                float(base_pos0[2].item()) + 0.56 + oz,
            )
            self._scene.draw_debug_arrow(pos=origin_m, vec=meas_vec, radius=0.012, color=(0.1, 0.6, 1.0, 0.95))

        # 3. 左右足の 3D 接地反力ベクトル（体重相当 N = 0.7 m，許容上限超えは赤色で警告）
        body_weight = float(self.reward_weights.get("body_weight_n", 343.0))
        force_scale = 0.7 / max(1.0, body_weight)
        max_cf = float(self.reward_weights.get("max_contact_force", 450.0))
        for foot_idx in (self._left_foot_idx, self._right_foot_idx):
            f_vec_t = contact_forces0[foot_idx]
            f_norm = float(torch.norm(f_vec_t).item())
            if f_norm > 5.0:
                vis_len = min(f_norm * force_scale, 1.8)
                ratio = vis_len / f_norm
                f_arrow = (
                    float(f_vec_t[0].item()) * ratio,
                    float(f_vec_t[1].item()) * ratio,
                    float(f_vec_t[2].item()) * ratio,
                )
                foot_p = links_pos0[foot_idx]
                f_origin = (
                    float(foot_p[0].item()) + ox,
                    float(foot_p[1].item()) + oy,
                    float(foot_p[2].item()) - 0.02 + oz,
                )
                f_color = (1.0, 0.1, 0.1, 0.95) if f_norm > max_cf else (1.0, 0.65, 0.0, 0.9)
                self._scene.draw_debug_arrow(pos=f_origin, vec=f_arrow, radius=0.012, color=f_color)

        # 4. 外乱プッシュ外力方向ベクトル（マゼンタ）
        if float(self.push_vis_timer[target_env].item()) > 0.0:
            pv = self.last_push_vel[target_env]
            push_vec = (float(pv[0].item()) * 1.5, float(pv[1].item()) * 1.5, 0.0)
            if math.hypot(push_vec[0], push_vec[1]) > 0.02:
                p_origin = (
                    float(base_pos0[0].item()) + ox,
                    float(base_pos0[1].item()) + oy,
                    float(base_pos0[2].item()) + 0.15 + oz,
                )
                self._scene.draw_debug_arrow(pos=p_origin, vec=push_vec, radius=0.018, color=(1.0, 0.1, 0.9, 0.95))

    def set_default_posture(
        self,
        envs_idx: int | list[int] | torch.Tensor | None = None,
        zero_velocity: bool = True,
    ) -> None:
        """ノミナル初期立位姿勢（qpos）をロボットエンティティに適用する．"""
        if not self._is_setup or self._default_dof_pos is None:
            raise RuntimeError("Robot joints are not set up yet. Call setup_dofs() after scene.build().")

        self._entity.set_dofs_position(
            self._default_dof_pos,
            dofs_idx_local=self._motor_dofs,
            envs_idx=envs_idx,
        )
        if zero_velocity:
            self._entity.zero_all_dofs_velocity(envs_idx=envs_idx)

    def set_pos(
        self,
        pos: tuple[float, float, float] | list[float] | torch.Tensor,
        envs_idx: int | list[int] | torch.Tensor | None = None,
    ) -> None:
        """ベースリンクのワールド位置 (x, y, z) [m] を設定する．"""
        self._entity.set_pos(pos, envs_idx=envs_idx)

    def set_quat(
        self,
        quat: tuple[float, float, float, float] | list[float] | torch.Tensor,
        envs_idx: int | list[int] | torch.Tensor | None = None,
    ) -> None:
        """ベースリンクのワールド姿勢クォータニオン (w, x, y, z) を設定する．"""
        self._entity.set_quat(quat, envs_idx=envs_idx)

    def control_dofs_position(
        self,
        target_dof_pos: torch.Tensor,
        envs_idx: int | list[int] | torch.Tensor | None = None,
    ) -> None:
        """可動モータ関節に対する目標関節角指令 [rad] を発行する（PD 位置制御）．"""
        if not self._is_setup:
            raise RuntimeError("Robot joints are not set up yet. Call setup_dofs() after scene.build().")
        self._entity.control_dofs_position(
            target_dof_pos,
            dofs_idx_local=self._motor_dofs,
            envs_idx=envs_idx,
        )

    def get_dof_pos(self, envs_idx: int | list[int] | torch.Tensor | None = None) -> torch.Tensor:
        """可動モータ関節角 [rad] を取得する．"""
        all_dof_pos = self._entity.get_dofs_position(envs_idx=envs_idx)
        return all_dof_pos[..., self._motor_dofs]

    def get_dof_vel(self, envs_idx: int | list[int] | torch.Tensor | None = None) -> torch.Tensor:
        """可動モータ関節角速度 [rad/s] を取得する．"""
        all_dof_vel = self._entity.get_dofs_velocity(envs_idx=envs_idx)
        return all_dof_vel[..., self._motor_dofs]

    def get_base_pos(self, envs_idx: int | list[int] | torch.Tensor | None = None) -> torch.Tensor:
        """ベースリンクのワールド位置 (x, y, z) [m] を取得する．"""
        return self._entity.get_pos(envs_idx=envs_idx)

    def get_base_quat(self, envs_idx: int | list[int] | torch.Tensor | None = None) -> torch.Tensor:
        """ベースリンクのワールド姿勢クォータニオン (w, x, y, z) を取得する．"""
        return self._entity.get_quat(envs_idx=envs_idx)

    # =========================================================================
    # rsl_rl.env.VecEnv 実装メソッド
    # =========================================================================

    def get_observations(self) -> TensorDict:
        """現在の観測履歴および特権観測を格納した TensorDict を返す．"""
        return TensorDict(
            {
                "policy": self.obs_history_buf.view(self.num_envs, -1),
                "privileged": self._compute_privileged_obs(),
            },
            batch_size=[self.num_envs],
        )

    def _log_physics_divergence(self, count: int, reason: str) -> None:
        """物理ソルバー発散検知時の発生カウンタ更新およびレート制限付き警告出力を行う．"""
        prev_calls = getattr(self, "_physics_diverged_log_calls", 0) + 1
        self._physics_diverged_log_calls = prev_calls
        self._physics_diverged_total = getattr(self, "_physics_diverged_total", 0) + count
        if prev_calls <= 5 or prev_calls % 100 == 0:
            print(
                f"[UnitreeG1] Warning ({reason}): step={self.common_step_counter}, "
                f"diverged_envs={count}, total_events={self._physics_diverged_total}",
                file=sys.stderr,
                flush=True,
            )

    def _sanitize_diverged_physics_states(self) -> None:
        """物理状態テンソルの非有限値・異常爆発を検知し，観測および報酬計算前に安全な有限値へ退避する．"""
        checks: tuple[tuple[torch.Tensor, float], ...] = (
            (self.base_pos, _MAX_SAFE_BASE_POS_OFFSET),
            (self.base_quat, _MAX_SAFE_QUAT_COMPONENT),
            (self.base_lin_vel, _MAX_SAFE_BASE_LIN_VEL),
            (self.base_ang_vel, _MAX_SAFE_BASE_ANG_VEL),
            (self.torso_quat, _MAX_SAFE_QUAT_COMPONENT),
            (self.torso_ang_vel, _MAX_SAFE_BASE_ANG_VEL),
            (self.dof_pos, _MAX_SAFE_DOF_POS),
            (self.dof_vel, _MAX_SAFE_DOF_VEL),
            (self.dof_torques, _MAX_SAFE_DOF_TORQUE),
            (self.feet_pos, _MAX_SAFE_BASE_POS_OFFSET),
            (self.feet_quat, _MAX_SAFE_QUAT_COMPONENT),
            (self.feet_vel, _MAX_SAFE_FEET_VEL),
            (self.feet_ang_vel, _MAX_SAFE_FEET_VEL),
            (self.feet_contact_forces, _MAX_SAFE_CONTACT_FORCE),
        )
        diverged = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        for tensor, max_abs in checks:
            flat = tensor.reshape(self.num_envs, -1)
            bad = (~torch.isfinite(flat)).any(dim=1) | (torch.abs(flat) > max_abs).any(dim=1)
            diverged |= bad

        self._physics_diverged_buf = diverged
        if not bool(diverged.any()):
            return

        bad_ids = torch.nonzero(diverged).squeeze(-1)
        self._log_physics_divergence(int(bad_ids.numel()), reason="physics_state_explosion")

        ident_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device, dtype=torch.float32)
        self.base_pos[bad_ids] = 0.0
        self.base_quat[bad_ids] = ident_quat
        self.base_lin_vel[bad_ids] = 0.0
        self.base_ang_vel[bad_ids] = 0.0
        self.torso_quat[bad_ids] = ident_quat
        self.torso_ang_vel[bad_ids] = 0.0
        self.dof_pos[bad_ids] = self.default_dof_pos.unsqueeze(0)
        self.dof_vel[bad_ids] = 0.0
        self.last_dof_vel[bad_ids] = 0.0
        self.dof_torques[bad_ids] = 0.0
        self.feet_pos[bad_ids] = 0.0
        self.feet_quat[bad_ids] = ident_quat.view(1, 1, 4)
        self.feet_vel[bad_ids] = 0.0
        self.feet_ang_vel[bad_ids] = 0.0
        self.feet_contact_forces[bad_ids] = 0.0
        self.feet_contact[bad_ids] = False
        self.knees_pos[bad_ids] = 0.0
        self.knees_vel[bad_ids] = 0.0
        self.knees_contact_forces[bad_ids] = 0.0
        self.knees_contact[bad_ids] = False

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """アクションを適用してシミュレーションを進め，観測，報酬，終了フラグ，付加情報を返す．"""
        # NaN/Inf を除去したうえで過度なハードクリップによる勾配消失を防ぐ緩やかな安全域（[-10, 10]）で制約
        self._raw_unclipped_actions = torch.nan_to_num(actions.to(self.device), nan=0.0, posinf=100.0, neginf=-100.0)
        actions_clean = torch.clamp(self._raw_unclipped_actions, -10.0, 10.0)
        self.actions = actions_clean

        # 制御遅延リングバッファ更新（環境別 0..max_delay_steps ステップ遅れを実機 DDS 遅延模擬として適用）
        self._action_delay_buf = torch.roll(self._action_delay_buf, shifts=1, dims=1)
        self._action_delay_buf[:, 0, :] = self.actions
        if self.enable_push and self.randomize_action_delay and self.max_delay_steps > 0:
            exec_actions = self._action_delay_buf[self._env_indices, self._action_delay_steps]
        else:
            exec_actions = self.actions

        # 関節グループ別アクションスケーリング: lower_body 時は上肢を保持し脚部のみポリシー駆動
        target_dof_pos = self.default_dof_pos.unsqueeze(0).expand(self.num_envs, -1).clone()
        if self.control_scope == "lower_body" and self._arm_idx_tensor is not None and self._arm_idx_tensor.numel() > 0:
            if self.enable_push and self.randomize_upper_arms:
                max_arm_step = self.arm_slew_rate * self.dt
                arm_delta = torch.clamp(
                    self.upper_arm_targets - self.upper_arm_cmd,
                    min=-max_arm_step,
                    max=max_arm_step,
                )
                self.upper_arm_cmd.add_(arm_delta)
                target_dof_pos[:, self._arm_idx_tensor] = self.upper_arm_cmd
            elif self._fixed_upper_arm_targets is not None:
                target_dof_pos[:, self._arm_idx_tensor] = self._fixed_upper_arm_targets.unsqueeze(0)

        target_ref_dof_pos = self._compute_active_ref_dof_pos()
        if self.kneel_ref_slew_rate > 0.0:
            max_ref_step = self.kneel_ref_slew_rate * self.dt
            ref_delta = torch.clamp(
                target_ref_dof_pos - self._curr_ref_dof_pos,
                min=-max_ref_step,
                max=max_ref_step,
            )
            self._curr_ref_dof_pos.add_(ref_delta)
        else:
            self._curr_ref_dof_pos.copy_(target_ref_dof_pos)

        act_idx = self._action_idx_tensor
        target_dof_pos[:, act_idx] = (
            self._curr_ref_dof_pos[:, act_idx] + self.action_scales[act_idx].unsqueeze(0) * exec_actions
        )
        if self.enable_push and self.randomize_joint_offset:
            target_dof_pos = target_dof_pos + self._joint_pos_offset
        self._raw_target_dof_pos.copy_(target_dof_pos)
        if self._dof_lower_limits is not None and self._dof_upper_limits is not None:
            target_dof_pos = torch.clamp(
                target_dof_pos,
                min=self._dof_lower_limits.unsqueeze(0),
                max=self._dof_upper_limits.unsqueeze(0),
            )
        self._last_target_dof_pos.copy_(target_dof_pos)

        # 物理シミュレーションステップ（Decimation 分進行）
        for sub_idx in range(self.decimation):
            self.control_dofs_position(target_dof_pos)
            if (
                self.enable_push
                and self.randomize_external_wrench
                and self._torso_idx >= 0
                and hasattr(self._entity, "apply_links_external_wrench")
            ):
                self._entity.apply_links_external_wrench(
                    force=self._ext_wrench_force,
                    links_idx_local=[self._torso_idx],
                )
            if self.enable_debug_vectors and sub_idx == self.decimation - 1:
                self._draw_eval_debug_vectors()
            self._scene.step()

        if self.enable_push and self.randomize_external_wrench:
            self._ext_wrench_timer -= self.dt
            wrench_due_ids = torch.nonzero(self._ext_wrench_timer <= 0.0).squeeze(-1)
            if wrench_due_ids.numel() > 0:
                self._resample_external_wrench(wrench_due_ids)

        # 録画中であれば現在のポリシー周期ステップのカメラフレームをレンダリング
        self.render_camera()

        self.common_step_counter += 1
        self.episode_length_buf += 1
        self.command_time += self.dt

        # ロボット状態の取得
        self.base_pos = self.get_base_pos()
        self.base_quat = self.get_base_quat()
        self.base_lin_vel = self._entity.get_vel()
        self.base_ang_vel = self._entity.get_ang()

        all_dof_pos = self._entity.get_dofs_position()
        all_dof_vel = self._entity.get_dofs_velocity()
        all_dof_forces = self._entity.get_dofs_force()
        self.dof_pos = all_dof_pos[:, self._motor_dofs]
        self.dof_vel = all_dof_vel[:, self._motor_dofs]
        self.dof_torques = all_dof_forces[:, self._motor_dofs]

        all_links_pos = self._entity.get_links_pos()
        all_links_quat = self._entity.get_links_quat()
        all_links_vel = self._entity.get_links_vel()
        all_links_ang = self._entity.get_links_ang()
        all_contact_forces = self._entity.get_links_net_contact_force()

        if self._torso_idx >= 0:
            self.torso_quat = all_links_quat[:, self._torso_idx, :]
            self.torso_ang_vel = all_links_ang[:, self._torso_idx, :]
        else:
            self.torso_quat = self.base_quat
            self.torso_ang_vel = self.base_ang_vel

        foot_indices = [self._left_foot_idx, self._right_foot_idx]
        self.feet_pos = all_links_pos[:, foot_indices, :]
        self.feet_quat = all_links_quat[:, foot_indices, :]
        self.feet_vel = all_links_vel[:, foot_indices, :]
        self.feet_ang_vel = all_links_ang[:, foot_indices, :]
        self.feet_contact_forces = all_contact_forces[:, foot_indices, :]
        self.feet_contact = self.feet_contact_forces[:, :, 2] > 5.0

        if self._left_knee_idx >= 0 and self._right_knee_idx >= 0:
            knee_indices = [self._left_knee_idx, self._right_knee_idx]
            self.knees_pos = all_links_pos[:, knee_indices, :]
            self.knees_vel = all_links_vel[:, knee_indices, :]
            kn_cf = all_contact_forces[:, knee_indices, :]
            # G1 MJCF では膝蓋・大腿遠位接触シェルが hip_yaw_link 側にも属するため両リンクの反力を合算
            if self._left_hip_yaw_idx >= 0 and self._right_hip_yaw_idx >= 0:
                kn_cf = kn_cf + all_contact_forces[:, [self._left_hip_yaw_idx, self._right_hip_yaw_idx], :]
            self.knees_contact_forces = kn_cf
            self.knees_contact = self.knees_contact_forces[:, :, 2] > 5.0
        else:
            self.knees_pos.zero_()
            self.knees_vel.zero_()
            self.knees_contact_forces.zero_()
            self.knees_contact.zero_()

        # 発散環境を観測・終了判定・報酬計算前にサニタイズし，reset_idx 前の rew_buf 汚染を防止
        self._sanitize_diverged_physics_states()

        # リセットおよび外乱印加の「前」に純粋な局所速度・姿勢・関節偏差・生体力学テレメトリを extras へ保存
        base_lin_vel_local = quat_rotate_inverse(self.base_quat, self.base_lin_vel)
        base_ang_vel_local = quat_rotate_inverse(self.base_quat, self.base_ang_vel)
        feet_diff_local = quat_rotate_inverse(self.base_quat, self.feet_pos[:, 0, :] - self.feet_pos[:, 1, :])
        if self._terrain is not None:
            f_terr_z = torch.stack(
                [
                    self._terrain.get_heights(self.feet_pos[:, 0, :2]),
                    self._terrain.get_heights(self.feet_pos[:, 1, :2]),
                ],
                dim=1,
            )
        else:
            f_terr_z = 0.0
        feet_clear_z = (self.feet_pos[:, :, 2] - f_terr_z) - self.foot_height_offset
        foot_rpy_l = quat_to_rpy(self.feet_quat[:, 0, :])
        foot_rpy_r = quat_to_rpy(self.feet_quat[:, 1, :])
        tilt_l_deg = torch.sqrt(torch.square(foot_rpy_l[:, 0]) + torch.square(foot_rpy_l[:, 1])) * (180.0 / math.pi)
        tilt_r_deg = torch.sqrt(torch.square(foot_rpy_r[:, 0]) + torch.square(foot_rpy_r[:, 1])) * (180.0 / math.pi)

        self.extras["cmd_vel"] = self.commands.clone()
        if self.enable_height_cmd:
            terrain_z_ext = self._terrain.get_heights(self.base_pos[:, :2]) if self._terrain is not None else 0.0
            base_h_ext = self.base_pos[:, 2] - terrain_z_ext
            self.extras["cmd_height"] = self.height_commands.clone()
            self.extras["base_height_m"] = base_h_ext
            self.extras["height_err_m"] = base_h_ext - self.height_commands
        if self.enable_pitch_cmd:
            pelvis_pitch_ext = quat_to_rpy(self.base_quat)[:, 1]
            self.extras["cmd_pitch"] = self.pitch_commands.clone()
            self.extras["pelvis_pitch_rad"] = pelvis_pitch_ext.clone()
            self.extras["pitch_err_rad"] = pelvis_pitch_ext - self.pitch_commands
        self.extras["base_lin_vel_local"] = base_lin_vel_local
        self.extras["base_ang_vel_local"] = base_ang_vel_local
        self.extras["base_rpy_deg"] = quat_to_rpy(self.base_quat) * (180.0 / math.pi)
        self.extras["torso_rpy_deg"] = quat_to_rpy(self.torso_quat) * (180.0 / math.pi)
        self.extras["dof_pos"] = self.dof_pos.clone()
        self.extras["dof_vel"] = self.dof_vel.clone()
        self.extras["dof_pos_err"] = self.dof_pos - self.default_dof_pos.unsqueeze(0)
        self.extras["feet_diff_local"] = feet_diff_local
        self.extras["feet_clear_z"] = feet_clear_z
        self.extras["foot_tilt_deg"] = 0.5 * (tilt_l_deg + tilt_r_deg)
        self.extras["feet_contact_force_norm"] = torch.norm(self.feet_contact_forces, dim=-1)

        # 歩行クロック位相の更新（真の外乱イベント発生中の静止時のみ動的に位相を回し，通常静止は自己誘発を禁止）
        lin_vel_xy_sq = torch.sum(torch.square(base_lin_vel_local[:, :2]), dim=1)
        is_pushed_stand = self.is_standing & (self.push_recovery_timer > 0.0) & (lin_vel_xy_sq > 0.01)
        active_step = ((~self.is_standing) | is_pushed_stand).float()
        self.gait_phase = (self.gait_phase + 2.0 * math.pi * self.gait_freq * self.dt * active_step) % (2.0 * math.pi)
        self.gait_phase = torch.where(active_step > 0.5, self.gait_phase, torch.zeros_like(self.gait_phase))

        # コマンド再サンプリング
        resample_env_ids = torch.nonzero(self.command_time >= self.resampling_time_s).squeeze(-1)
        if len(resample_env_ids) > 0:
            self._resample_commands(resample_env_ids)
            self.command_time[resample_env_ids] = 0.0

        # 観測ベクトルの更新
        self._update_observations()

        # 終了判定と報酬計算（外乱プッシュによる報酬汚染を防ぐため，外乱印加前に報酬を計算）
        self._check_termination()
        self._compute_rewards()

        # 外乱リカバリー・可視化タイマーの減衰更新
        self.push_recovery_timer = torch.clamp(self.push_recovery_timer - self.dt, min=0.0)
        self.push_vis_timer = torch.clamp(self.push_vis_timer - self.dt, min=0.0)

        # 報酬計算の「後」に環境別分散インパルス外乱プッシュを実行し，対象環境の最新観測を即時同期
        push_env_ids = torch.nonzero(
            (self.episode_length_buf % self.push_interval_steps == 0) & (self.episode_length_buf > 0)
        ).squeeze(-1)
        if push_env_ids.numel() > 0:
            if self._push_robots(push_env_ids):
                updated_obs = self._compute_single_obs()
                self.obs_history_buf[push_env_ids, -1, :] = updated_obs[push_env_ids]

        resets_to_return = self.reset_buf.clone()

        # 滞空時間および接地履歴の更新（報酬計算後に現フレーム接地状態を保存）
        contact_filt = self.feet_contact | self.last_contacts
        self.feet_air_time = torch.where(contact_filt, torch.zeros_like(self.feet_air_time), self.feet_air_time)
        self.last_contacts.copy_(self.feet_contact)
        self.last_knee_contacts.copy_(self.knees_contact)

        # 終了した環境の自動リセットおよび Eden 性能連動カリキュラムの更新
        env_ids_to_reset = torch.nonzero(self.reset_buf).squeeze(-1)
        if len(env_ids_to_reset) > 0:
            if self.curriculum_mode == "performance_gated" and self.enable_push:
                finished_mean = float(self.episode_length_buf[env_ids_to_reset].float().mean().item())
                frac = min(1.0, float(len(env_ids_to_reset)) / max(1.0, 0.25 * float(self.num_envs)))
                alpha = 0.05 + 0.15 * frac
                self._curriculum_ep_len_ema = (1.0 - alpha) * self._curriculum_ep_len_ema + alpha * finished_mean
            self.reset_idx(env_ids_to_reset)

        if self.curriculum_mode == "performance_gated" and self.enable_push:
            eff_ep_len = max(self._curriculum_ep_len_ema, float(self.episode_length_buf.float().mean().item()))
            if (
                self._curriculum_track_lin_ema >= self.curriculum_gate_track_lin
                and eff_ep_len >= self.curriculum_gate_ep_len
            ):
                self._curriculum_level = min(1.0, self._curriculum_level + self.curriculum_gate_step_rate)
            self.extras["curriculum_level"] = self._curriculum_level
            self.extras["curriculum_track_lin_ema"] = self._curriculum_track_lin_ema
            self.extras["curriculum_ep_len_ema"] = self._curriculum_ep_len_ema

        self.last_last_actions.copy_(self.last_actions)
        self.last_actions.copy_(self.actions)
        self.last_dof_vel.copy_(self.dof_vel)

        return self.get_observations(), self.rew_buf, resets_to_return, self.extras

    def reset(self) -> TensorDict:
        """全並列環境を初期化して観測を返す．"""
        all_envs = torch.arange(self.num_envs, device=self.device)
        self.reset_idx(all_envs)
        return self.get_observations()

    def reset_idx(self, env_ids: torch.Tensor) -> None:
        """指定した環境インデックス群を初期化し，すべての状態バッファを完全同期する．"""
        if len(env_ids) == 0:
            return

        n = len(env_ids)

        # エピソード開始時の環境別ドメインランダマイゼーション適用およびコマンド・上肢目標の再サンプル
        self._apply_domain_randomization(env_ids)
        self._resample_external_wrench(env_ids)
        self.feet_pos[env_ids] = 0.0
        self._is_kneeling_latched[env_ids] = False
        self._resample_commands(env_ids)

        # 初期スポーン位置の設定（MJCF 既定値 0.793 m に自動追従．地形指定時はタイルもランダム化）
        spawn_z = float(self._spawn_pos[2])
        if self._terrain is not None:
            spawn_positions = self._terrain.sample_spawn_positions(
                num_envs=n,
                z_offset=spawn_z,
                randomize_tiles=True,
                device=self.device,
            )
        else:
            spawn_positions = (
                torch.tensor([self._spawn_pos[0], self._spawn_pos[1], spawn_z], device=self.device, dtype=torch.float32)
                .unsqueeze(0)
                .repeat(n, 1)
            )
        self.set_pos(spawn_positions, envs_idx=env_ids)

        has_arms = self._arm_idx_tensor is not None and self._arm_idx_tensor.numel() > 0
        init_dof_pos = self.default_dof_pos.unsqueeze(0).repeat(n, 1)
        if has_arms:
            assert self._arm_idx_tensor is not None
            if self.control_scope == "lower_body" and self.enable_push and self.randomize_upper_arms:
                self.upper_arm_cmd[env_ids] = self.upper_arm_targets[env_ids]
                init_dof_pos[:, self._arm_idx_tensor] = self.upper_arm_targets[env_ids]
            elif self.control_scope == "lower_body" and self._fixed_upper_arm_targets is not None:
                self.upper_arm_cmd[env_ids] = self._fixed_upper_arm_targets.unsqueeze(0)
                init_dof_pos[:, self._arm_idx_tensor] = self.upper_arm_cmd[env_ids]
            else:
                self.upper_arm_cmd[env_ids] = self.default_dof_pos[self._arm_idx_tensor].unsqueeze(0)

        if self.enable_push and self.randomize_init_pose:
            roll = (torch.rand(n, device=self.device, dtype=torch.float32) * 2.0 - 1.0) * self.init_roll_pitch_range
            pitch = (torch.rand(n, device=self.device, dtype=torch.float32) * 2.0 - 1.0) * self.init_roll_pitch_range
            yaw = (torch.rand(n, device=self.device, dtype=torch.float32) * 2.0 - 1.0) * self.init_yaw_range
            init_quat = rpy_to_quat(torch.stack([roll, pitch, yaw], dim=-1))
            if self.init_dof_pos_noise > 0.0:
                dof_noise = (torch.rand_like(init_dof_pos) * 2.0 - 1.0) * self.init_dof_pos_noise
                init_dof_pos = init_dof_pos + dof_noise
            if self._dof_lower_limits is not None and self._dof_upper_limits is not None:
                init_dof_pos = torch.clamp(
                    init_dof_pos,
                    min=self._dof_lower_limits.unsqueeze(0),
                    max=self._dof_upper_limits.unsqueeze(0),
                )
            self.set_quat(init_quat, envs_idx=env_ids)
            self._entity.set_dofs_position(
                init_dof_pos,
                dofs_idx_local=self._motor_dofs,
                envs_idx=env_ids,
            )
            self._entity.zero_all_dofs_velocity(envs_idx=env_ids)
        else:
            init_quat = (
                torch.tensor(self._spawn_quat, device=self.device, dtype=torch.float32).unsqueeze(0).repeat(n, 1)
            )
            self.set_quat(init_quat, envs_idx=env_ids)
            if self.control_scope == "lower_body" and self._fixed_upper_arm_targets is not None:
                self._entity.set_dofs_position(
                    init_dof_pos,
                    dofs_idx_local=self._motor_dofs,
                    envs_idx=env_ids,
                )
                self._entity.zero_all_dofs_velocity(envs_idx=env_ids)
            else:
                # ノミナル初期姿勢（qpos）の適用と速度ゼロ化
                self.set_default_posture(envs_idx=env_ids, zero_velocity=True)

        # 状態バッファの完全同期（観測履歴への転倒状態混入を根絶）
        self.base_pos[env_ids] = spawn_positions
        self.base_quat[env_ids] = init_quat
        self.base_lin_vel[env_ids] = 0.0
        self.base_ang_vel[env_ids] = 0.0
        self.torso_quat[env_ids] = init_quat
        self.torso_ang_vel[env_ids] = 0.0
        self.dof_pos[env_ids] = init_dof_pos
        self.dof_vel[env_ids] = 0.0
        self.last_dof_vel[env_ids] = 0.0
        self.dof_torques[env_ids] = 0.0

        # 足部初期位置・速度・接地状態・滞空時間の同期（Unitree G1 MJCF 足部基準オフセット）
        foot_z = spawn_positions[:, 2] - spawn_z + self.foot_height_offset
        half_foot_y = 0.5 * float(self.nominal_feet_distance)
        self.feet_pos[env_ids, 0, 0] = spawn_positions[:, 0] - 0.0260
        self.feet_pos[env_ids, 0, 1] = spawn_positions[:, 1] + half_foot_y
        self.feet_pos[env_ids, 0, 2] = foot_z
        self.feet_pos[env_ids, 1, 0] = spawn_positions[:, 0] - 0.0260
        self.feet_pos[env_ids, 1, 1] = spawn_positions[:, 1] - half_foot_y
        self.feet_pos[env_ids, 1, 2] = foot_z
        self.feet_quat[env_ids] = init_quat.unsqueeze(1)
        self.feet_vel[env_ids] = 0.0
        self.feet_ang_vel[env_ids] = 0.0
        self.feet_contact_forces[env_ids] = 0.0
        self.feet_contact[env_ids] = True
        self.last_contacts[env_ids] = True
        self.feet_air_time[env_ids] = 0.0
        self.knees_pos[env_ids, 0, 0] = spawn_positions[:, 0]
        self.knees_pos[env_ids, 0, 1] = spawn_positions[:, 1] + half_foot_y
        self.knees_pos[env_ids, 0, 2] = spawn_positions[:, 2] - spawn_z + 0.354
        self.knees_pos[env_ids, 1, 0] = spawn_positions[:, 0]
        self.knees_pos[env_ids, 1, 1] = spawn_positions[:, 1] - half_foot_y
        self.knees_pos[env_ids, 1, 2] = spawn_positions[:, 2] - spawn_z + 0.354
        self.knees_vel[env_ids] = 0.0
        self.knees_contact_forces[env_ids] = 0.0
        self.knees_contact[env_ids] = False
        self.last_knee_contacts[env_ids] = False
        self.push_recovery_timer[env_ids] = 0.0
        self.push_vis_timer[env_ids] = 0.0
        self.last_push_vel[env_ids] = 0.0

        # アクションおよびエピソード管理バッファのリセット
        self.actions[env_ids] = 0.0
        self.last_actions[env_ids] = 0.0
        self.last_last_actions[env_ids] = 0.0
        self._raw_unclipped_actions[env_ids] = 0.0
        self._action_delay_buf[env_ids] = 0.0
        self._last_target_dof_pos[env_ids] = self.default_dof_pos.unsqueeze(0)
        self._raw_target_dof_pos[env_ids] = self.default_dof_pos.unsqueeze(0)
        self._curr_ref_dof_pos[env_ids] = self.default_dof_pos.unsqueeze(0)
        self.episode_length_buf[env_ids] = 0
        self.command_time[env_ids] = 0.0
        self.reset_buf[env_ids] = False
        self.timeout_buf[env_ids] = False
        self.fall_down_buf[env_ids] = False
        self.excess_tilt_buf[env_ids] = False
        self._physics_diverged_buf[env_ids] = False

        # 歩行位相のサンプリング（静止環境では位相を 0 に統一）
        random_phase = torch.where(
            torch.rand(n, device=self.device) > 0.5,
            torch.zeros(n, device=self.device),
            torch.full((n,), math.pi, device=self.device),
        )
        self.gait_phase[env_ids] = torch.where(
            self.is_standing[env_ids],
            torch.zeros(n, device=self.device),
            random_phase,
        )

        # 同期済みの初期状態から初期観測を計算し，履歴バッファ全体を満たす
        single_obs = self._compute_single_obs()
        for h in range(self.history_len):
            self.obs_history_buf[env_ids, h, :] = single_obs[env_ids]

    def _resample_height_and_arm_targets(self, env_ids: torch.Tensor) -> None:
        """目標ベース高さコマンド・骨盤ピッチコマンドおよび上肢ポーズランダマイザ目標角を更新する．"""
        n = len(env_ids)
        if self.enable_height_cmd:
            if self._fixed_height is not None:
                self.height_commands[env_ids] = self._fixed_height
            else:
                min_h, max_h = self.height_cmd_range
                span = max(0.0, max_h - min_h)
                progress = self._get_curriculum_progress(self.height_curriculum_iters)
                curr_frac = self.height_curriculum_start + (1.0 - self.height_curriculum_start) * progress
                curr_min_h = max_h - span * curr_frac
                if curr_min_h < self.walk_min_height - 1e-4 and (
                    self.deep_crouch_prob > 0.0 or (self.kneel_enabled and self.kneel_prob > 0.0)
                ):
                    u_h = torch.rand(n, device=self.device)
                    nom_mask = u_h < self.height_nominal_prob
                    has_kneel_band = (
                        self.kneel_enabled
                        and self.kneel_prob > 0.0
                        and curr_min_h < (self.kneel_threshold_height - 1e-4)
                    )
                    if has_kneel_band:
                        kneel_cut = self.height_nominal_prob + self.kneel_prob
                        deep_cut = kneel_cut + self.deep_crouch_prob
                        kneel_mask = (u_h >= self.height_nominal_prob) & (u_h < kneel_cut)
                        deep_mask = (u_h >= kneel_cut) & (u_h < deep_cut)
                        h_kneel = curr_min_h + torch.rand(n, device=self.device, dtype=torch.float32) * max(
                            0.0, self.kneel_threshold_height - curr_min_h
                        )
                        deep_lo = min(self.walk_min_height, max(curr_min_h, self.kneel_threshold_height))
                        h_deep = deep_lo + torch.rand(n, device=self.device, dtype=torch.float32) * max(
                            0.0, self.walk_min_height - deep_lo
                        )
                    else:
                        kneel_mask = torch.zeros(n, device=self.device, dtype=torch.bool)
                        deep_mask = (u_h >= self.height_nominal_prob) & (
                            u_h < self.height_nominal_prob + self.deep_crouch_prob
                        )
                        h_kneel = torch.full((n,), curr_min_h, device=self.device, dtype=torch.float32)
                        h_deep = curr_min_h + torch.rand(n, device=self.device, dtype=torch.float32) * max(
                            0.0, self.walk_min_height - curr_min_h
                        )
                    walk_lo = min(max_h, self.walk_min_height)
                    h_walk = walk_lo + torch.rand(n, device=self.device, dtype=torch.float32) * max(
                        0.0, max_h - walk_lo
                    )
                    sampled_h = torch.where(kneel_mask, h_kneel, torch.where(deep_mask, h_deep, h_walk))
                    self.height_commands[env_ids] = torch.where(
                        nom_mask,
                        torch.full_like(sampled_h, self.nominal_base_height),
                        sampled_h,
                    )
                else:
                    sampled_h = curr_min_h + torch.rand(n, device=self.device, dtype=torch.float32) * (
                        max_h - curr_min_h
                    )
                    nom_mask = torch.rand(n, device=self.device) < self.height_nominal_prob
                    self.height_commands[env_ids] = torch.where(
                        nom_mask,
                        torch.full_like(sampled_h, self.nominal_base_height),
                        sampled_h,
                    )
            self._update_kneel_latch_and_side(env_ids, allow_feet_tiebreak=True)

        if self.enable_pitch_cmd:
            if self._fixed_pitch is not None:
                self.pitch_commands[env_ids] = float(self._fixed_pitch)
            else:
                min_p, max_p = self.pitch_cmd_range
                prog_p = self._get_curriculum_progress(self.pitch_curriculum_iters)
                curr_p_frac = self.pitch_curriculum_start + (1.0 - self.pitch_curriculum_start) * prog_p
                curr_min_p = min_p * curr_p_frac
                curr_max_p = max_p * curr_p_frac
                p_sampled = curr_min_p + torch.rand(n, device=self.device, dtype=torch.float32) * max(
                    0.0, curr_max_p - curr_min_p
                )
                nom_p_mask = torch.rand(n, device=self.device) < self.pitch_nominal_prob
                p_sampled = torch.where(nom_p_mask, torch.zeros_like(p_sampled), p_sampled)
                min_req_pitch = self._compute_deep_min_pitch(self.height_commands[env_ids])
                self.pitch_commands[env_ids] = torch.clamp(
                    torch.maximum(p_sampled, min_req_pitch),
                    min=min_p,
                    max=max_p,
                )

        if self._arm_idx_tensor is None or self._arm_idx_tensor.numel() == 0:
            return

        default_arms = self.default_dof_pos[self._arm_idx_tensor]
        if self._fixed_upper_arm_targets is not None:
            self.upper_arm_targets[env_ids] = self._fixed_upper_arm_targets.unsqueeze(0)
        elif self.randomize_upper_arms and self.enable_push:
            progress_arm = self._get_curriculum_progress(self.arm_curriculum_iters)
            arm_scale = self.arm_curriculum_start + (self.arm_curriculum_end - self.arm_curriculum_start) * progress_arm
            if self._upper_pose_scale is not None and self._upper_pose_scale.numel() == self._arm_idx_tensor.numel():
                eff_scale = torch.clamp(self._upper_pose_scale * arm_scale, min=0.0, max=1.0)
            else:
                eff_scale = torch.full(
                    (self._arm_idx_tensor.numel(),),
                    max(0.0, min(1.0, arm_scale * self.arm_pose_scale)),
                    device=self.device,
                    dtype=torch.float32,
                )
            if self._dof_lower_limits is not None and self._dof_upper_limits is not None:
                low_arm = self._dof_lower_limits[self._arm_idx_tensor]
                high_arm = self._dof_upper_limits[self._arm_idx_tensor]
            else:
                low_arm = default_arms - 0.5
                high_arm = default_arms + 0.5
            low_span = default_arms + eff_scale * (low_arm - default_arms)
            high_span = default_arms + eff_scale * (high_arm - default_arms)
            u_arm = torch.rand(n, self._arm_idx_tensor.numel(), device=self.device, dtype=torch.float32)
            sampled_arms = low_span.unsqueeze(0) + u_arm * (high_span - low_span).unsqueeze(0)
            nom_arm_mask = (torch.rand(n, device=self.device) < self.arm_nominal_prob).unsqueeze(-1)
            self.upper_arm_targets[env_ids] = torch.where(nom_arm_mask, default_arms.unsqueeze(0), sampled_arms)
        else:
            self.upper_arm_targets[env_ids] = default_arms.unsqueeze(0)

    def _resample_commands(self, env_ids: torch.Tensor) -> None:
        """速度目標コマンド (vx, vy, wz)，目標高さ，骨盤ピッチ，上肢ランダム目標を更新する．"""
        if len(env_ids) == 0:
            return

        self._resample_height_and_arm_targets(env_ids)

        if self._fixed_command is not None:
            cmd_expanded = self._fixed_command.unsqueeze(0).expand(len(env_ids), -1).clone()
            is_stand_fixed = torch.full(
                (len(env_ids),),
                float(torch.norm(self._fixed_command).item()) < 1e-3,
                device=self.device,
                dtype=torch.bool,
            )
            if self.enable_height_cmd:
                deep_stand = self.height_commands[env_ids] < (self.walk_min_height - 1e-4)
                cmd_expanded = torch.where(deep_stand.unsqueeze(-1), torch.zeros_like(cmd_expanded), cmd_expanded)
                is_stand_fixed = is_stand_fixed | deep_stand
            self.commands[env_ids, :] = cmd_expanded
            self.is_standing[env_ids] = is_stand_fixed
            return

        n = len(env_ids)
        u = torch.rand(n, device=self.device)

        p1 = self.standing_prob
        p2 = p1 + self.forward_prob
        p3 = p2 + self.backward_prob
        p4 = p3 + self.lateral_prob
        p5 = p4 + self.turn_prob

        stand_mask = u < p1
        fwd_mask = (u >= p1) & (u < p2)
        bwd_mask = (u >= p2) & (u < p3)
        lat_mask = (u >= p3) & (u < p4)
        turn_mask = (u >= p4) & (u < p5)
        omni_mask = u >= p5

        min_x, max_x = self.command_ranges["lin_vel_x"]
        min_y, max_y = self.command_ranges["lin_vel_y"]
        min_w, max_w = self.command_ranges["ang_vel_yaw"]

        vel_upgraded = (
            self._curriculum_level >= 0.35
            if self.curriculum_mode == "performance_gated"
            else self.common_step_counter >= self.vel_curriculum_iter * 24
        )
        if self.enable_velocity_curriculum and vel_upgraded:
            min_x, max_x = max(float(min_x), -0.8), min(float(max_x), 1.5)
            min_y, max_y = max(float(min_y), -0.5), min(float(max_y), 0.5)
        elif self.enable_velocity_curriculum:
            min_x, max_x = max(float(min_x), -0.5), min(float(max_x), 1.0)
            min_y, max_y = max(float(min_y), -0.4), min(float(max_y), 0.4)

        vx = torch.zeros(n, device=self.device, dtype=torch.float32)
        vy = torch.zeros(n, device=self.device, dtype=torch.float32)
        wz = torch.zeros(n, device=self.device, dtype=torch.float32)

        # モード 2: 純粋前進歩行 (vx in [0.20, min(0.80, max_x)], vy = 0, wz = 0)
        fwd_max = min(0.80, float(max_x))
        vx_fwd = 0.20 + torch.rand(n, device=self.device) * max(0.05, fwd_max - 0.20)
        vx = torch.where(fwd_mask, vx_fwd, vx)

        # モード 3: 純粋後退歩行 (vx in [max(-0.50, min_x), -0.20], vy = 0, wz = 0)
        bwd_min = max(-0.50, float(min_x))
        vx_bwd = bwd_min + torch.rand(n, device=self.device) * max(0.05, -0.20 - bwd_min)
        vx = torch.where(bwd_mask, vx_bwd, vx)

        # モード 4: 純粋横歩き並進 (vx = 0, |vy| in [0.15, min(0.35, max_y)], wz = 0)
        lat_max = min(0.35, float(max_y))
        lat_mag = 0.15 + torch.rand(n, device=self.device) * max(0.05, lat_max - 0.15)
        lat_sign = torch.where(torch.rand(n, device=self.device) > 0.5, 1.0, -1.0)
        vy = torch.where(lat_mask, lat_sign * lat_mag, vy)

        # モード 5: 純粋その場旋回 (vx = 0, vy = 0, |wz| in [0.25, min(0.75, max_w)])
        turn_max = min(0.75, float(max_w))
        turn_mag = 0.25 + torch.rand(n, device=self.device) * max(0.05, turn_max - 0.25)
        turn_sign = torch.where(torch.rand(n, device=self.device) > 0.5, 1.0, -1.0)
        wz = torch.where(turn_mask, turn_sign * turn_mag, wz)

        # モード 6: 複合全方位歩行
        vx_omni = min_x + torch.rand(n, device=self.device) * (max_x - min_x)
        vy_omni = min_y + torch.rand(n, device=self.device) * (max_y - min_y)
        wz_omni = min_w + torch.rand(n, device=self.device) * (max_w - min_w)
        vx_omni = torch.where(torch.abs(vx_omni) < self.deadband_lin_vel_x, torch.zeros_like(vx_omni), vx_omni)
        vy_omni = torch.where(torch.abs(vy_omni) < self.deadband_lin_vel_y, torch.zeros_like(vy_omni), vy_omni)
        wz_omni = torch.where(torch.abs(wz_omni) < self.deadband_ang_vel_yaw, torch.zeros_like(wz_omni), wz_omni)

        vx = torch.where(omni_mask, vx_omni, vx)
        vy = torch.where(omni_mask, vy_omni, vy)
        wz = torch.where(omni_mask, wz_omni, wz)

        # 静止マスク・深しゃがみ域（< walk_min_height）・全成分ゼロの場合は完全静止コマンドに設定
        cmd_norm = torch.sqrt(vx**2 + vy**2 + wz**2)
        deep_stand_mask = (
            self.height_commands[env_ids] < (self.walk_min_height - 1e-4)
            if self.enable_height_cmd
            else torch.zeros(n, device=self.device, dtype=torch.bool)
        )
        is_stand_cmd = stand_mask | deep_stand_mask | (cmd_norm < 1e-3)

        vx = torch.where(is_stand_cmd, torch.zeros_like(vx), vx)
        vy = torch.where(is_stand_cmd, torch.zeros_like(vy), vy)
        wz = torch.where(is_stand_cmd, torch.zeros_like(wz), wz)

        self.commands[env_ids, 0] = vx
        self.commands[env_ids, 1] = vy
        self.commands[env_ids, 2] = wz
        self.is_standing[env_ids] = is_stand_cmd

    def _compute_single_obs(self) -> torch.Tensor:
        """現在の 1 フレーム分の観測テンソル（(13..18) + 3 * num_actions 次元）を計算する．"""
        base_lin_vel_local = quat_rotate_inverse(self.base_quat, self.base_lin_vel)
        base_ang_vel_local = quat_rotate_inverse(self.base_quat, self.base_ang_vel)
        projected_gravity = get_gravity_orientation(self.base_quat)
        act_idx = self._action_idx_tensor
        dof_pos_err = self.dof_pos[:, act_idx] - self.default_dof_pos[act_idx].unsqueeze(0)

        # 歩行クロック（通常静止時は [0, 1, 0, 1]，片膝立ち時は左右非対称キュー [0, ±1, 0, ∓1] で対称正則化整合）
        lin_vel_xy_sq = torch.sum(torch.square(base_lin_vel_local[:, :2]), dim=1)
        is_kneel = self._get_is_kneel_mask()
        is_pushed_stand = self.is_standing & (self.push_recovery_timer > 0.0) & (lin_vel_xy_sq > 0.01) & (~is_kneel)
        active_step_bool = ((~self.is_standing) | is_pushed_stand) & (~is_kneel)
        active_mask = active_step_bool.float().unsqueeze(-1)
        sin_l = torch.sin(self.gait_phase).unsqueeze(-1) * active_mask
        kneel_cos_l = torch.where(
            self.kneel_side.unsqueeze(-1) >= 0.0,
            torch.ones_like(sin_l),
            -torch.ones_like(sin_l),
        )
        kneel_cos_r = -kneel_cos_l
        cos_l = torch.where(
            active_step_bool.unsqueeze(-1),
            torch.cos(self.gait_phase).unsqueeze(-1),
            torch.where(is_kneel.unsqueeze(-1), kneel_cos_l, torch.ones_like(sin_l)),
        )
        sin_r = torch.sin(self.gait_phase + math.pi).unsqueeze(-1) * active_mask
        cos_r = torch.where(
            active_step_bool.unsqueeze(-1),
            torch.cos(self.gait_phase + math.pi).unsqueeze(-1),
            torch.where(is_kneel.unsqueeze(-1), kneel_cos_r, torch.ones_like(sin_r)),
        )
        clock = torch.cat([sin_l, cos_l, sin_r, cos_r], dim=-1)

        ang_scale = float(self.obs_scales.get("ang_vel", 0.25))
        lin_scale = float(self.obs_scales.get("lin_vel", 2.0))
        dof_pos_scale = float(self.obs_scales.get("dof_pos", 1.0))
        dof_vel_scale = float(self.obs_scales.get("dof_vel", 0.05))

        ang_vel_scaled = base_ang_vel_local * ang_scale
        lin_vel_scaled = base_lin_vel_local * lin_scale
        dof_pos_scaled = dof_pos_err * dof_pos_scale
        dof_vel_scaled = self.dof_vel[:, act_idx] * dof_vel_scale

        # 学習時（enable_push=True かつ add_noise=True）のみ Actor 観測に一様ノイズを重畳
        if self.enable_push and self.add_noise:
            projected_gravity = projected_gravity + (torch.rand_like(projected_gravity) * 2.0 - 1.0) * self.gravity_noise
            ang_vel_scaled = ang_vel_scaled + (torch.rand_like(ang_vel_scaled) * 2.0 - 1.0) * (
                self.ang_vel_noise * ang_scale
            )
            dof_pos_scaled = dof_pos_scaled + (torch.rand_like(dof_pos_scaled) * 2.0 - 1.0) * (
                self.dof_pos_noise * dof_pos_scale
            )
            dof_vel_scaled = dof_vel_scaled + (torch.rand_like(dof_vel_scaled) * 2.0 - 1.0) * (
                self.dof_vel_noise * dof_vel_scale
            )

        obs_parts = [
            self.commands * float(self.obs_scales.get("commands", 1.0)),
        ]
        if self.enable_height_cmd:
            obs_parts.append((self.height_commands - self.nominal_base_height).unsqueeze(-1))
        if self.enable_pitch_cmd:
            obs_parts.append(self.pitch_commands.unsqueeze(-1))
        obs_parts.extend(
            [
                projected_gravity,
                ang_vel_scaled,
            ]
        )
        if self.include_actor_lin_vel:
            obs_parts.append(lin_vel_scaled)
        obs_parts.extend(
            [
                dof_pos_scaled,
                dof_vel_scaled,
                self.actions,
            ]
        )
        if self.include_upper_body_obs and self._arm_idx_tensor is not None and self._arm_idx_tensor.numel() > 0:
            upper_pos_err = (
                self.dof_pos[:, self._arm_idx_tensor] - self.default_dof_pos[self._arm_idx_tensor].unsqueeze(0)
            )
            upper_pos_scaled = upper_pos_err * dof_pos_scale
            if self.enable_push and self.add_noise:
                upper_pos_scaled = upper_pos_scaled + (torch.rand_like(upper_pos_scaled) * 2.0 - 1.0) * (
                    self.dof_pos_noise * dof_pos_scale
                )
            obs_parts.append(upper_pos_scaled)
        obs_parts.append(clock)
        obs = torch.cat(obs_parts, dim=-1)
        return obs

    def _compute_height_scan(self) -> torch.Tensor:
        """ロボットの現在位置・ヨー角基準で局所周辺グリッド（17×11）の相対地形高さを計算する．"""
        yaw = quat_to_rpy(self.base_quat)[:, 2]
        cos_y = torch.cos(yaw).unsqueeze(1)
        sin_y = torch.sin(yaw).unsqueeze(1)
        dx = self._height_scan_offsets[:, 0].unsqueeze(0)
        dy = self._height_scan_offsets[:, 1].unsqueeze(0)
        world_x = self.base_pos[:, 0:1] + cos_y * dx - sin_y * dy
        world_y = self.base_pos[:, 1:2] + sin_y * dx + cos_y * dy
        world_xy = torch.stack([world_x, world_y], dim=-1)
        if self._terrain is not None:
            terrain_z = self._terrain.get_heights(world_xy)
        else:
            terrain_z = torch.zeros((self.num_envs, 187), device=self.device, dtype=torch.float32)
        return torch.clamp((self.base_pos[:, 2:3] - self.nominal_base_height) - terrain_z, -1.0, 1.0)

    def _compute_privileged_obs(self) -> torch.Tensor:
        """Critic 向けの特権観測テンソル（200 次元，include_dr_privileged 時は 210 次元，無雑音）を計算する．"""
        height_scan = self._compute_height_scan()
        base_lin_vel_local = quat_rotate_inverse(self.base_quat, self.base_lin_vel)
        base_ang_vel_local = quat_rotate_inverse(self.base_quat, self.base_ang_vel)
        parts = [
            height_scan,
            base_lin_vel_local * 2.0,
            base_ang_vel_local * 0.25,
            self.feet_contact_forces.reshape(self.num_envs, 6) / 300.0,
            self._current_friction,
        ]
        if self.include_dr_privileged:
            parts.extend(
                [
                    self._ext_wrench_force[:, 0, :] / 20.0,
                    self._current_wrist_mass_delta,
                    self._current_base_mass_delta / 5.0,
                    self._current_torso_com_delta / 0.05,
                ]
            )
        return torch.cat(parts, dim=-1)

    def _update_observations(self) -> None:
        """最新の観測を履歴バッファにプッシュする．"""
        single_obs = self._compute_single_obs()
        self.obs_history_buf = torch.roll(self.obs_history_buf, shifts=-1, dims=1)
        self.obs_history_buf[:, -1, :] = single_obs

    def _compute_limb_impact_penalties(
        self,
        contacts: torch.Tensor,
        last_contacts: torch.Tensor,
        contact_forces: torch.Tensor,
        clear_z: torch.Tensor,
        vel_z: torch.Tensor,
        active_mask: torch.Tensor,
        body_w: float,
        impact_ratio: float,
        max_cf: float,
        near_lo: float,
        near_hi: float,
        vel_thresh: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """足底・膝リンク共通の初着地衝撃・過剰反力・近接下降速度ペナルティを算出する．"""
        first_contact = contacts & (~last_contacts)
        forces_safe = _bound_finite(contact_forces, _MAX_SAFE_CONTACT_FORCE)
        force_norm = torch.norm(forces_safe, dim=-1)
        impact_excess = (
            torch.clamp(force_norm - impact_ratio * body_w, min=0.0) if body_w > 0.0 else force_norm
        )
        force_first = torch.where(first_contact, impact_excess, torch.zeros_like(impact_excess))
        p_soft_raw = torch.sum(force_first, dim=1)
        p_soft = torch.where(active_mask, p_soft_raw, torch.zeros_like(p_soft_raw))

        excess_cf = torch.clamp(force_norm - max_cf, min=0.0)
        p_forces = torch.sum(torch.square(excess_cf), dim=1)

        near_ground = (clear_z >= near_lo) & (clear_z < near_hi) & (~contacts)
        fast_down = torch.clamp(-vel_z - vel_thresh, min=0.0)
        p_vel_raw = torch.sum(
            torch.where(near_ground, torch.square(fast_down), torch.zeros_like(fast_down)),
            dim=1,
        )
        p_vel = torch.where(active_mask, p_vel_raw, torch.zeros_like(p_vel_raw))
        return p_soft, p_forces, p_vel, force_norm

    def _compute_rewards(self) -> None:
        """Unitree G1 歩行強化学習向け報酬群（torso_link 直接姿勢制御・variable_posture・dt スケーリング）を計算する．"""
        w = self.reward_weights
        base_pos_safe = _bound_finite(self.base_pos, _MAX_SAFE_BASE_POS_OFFSET)
        base_lin_vel_safe = _bound_finite(self.base_lin_vel, _MAX_SAFE_BASE_LIN_VEL)
        base_ang_vel_safe = _bound_finite(self.base_ang_vel, _MAX_SAFE_BASE_ANG_VEL)
        torso_ang_vel_safe = _bound_finite(self.torso_ang_vel, _MAX_SAFE_BASE_ANG_VEL)
        dof_pos_safe = _bound_finite(self.dof_pos, _MAX_SAFE_DOF_POS)
        dof_vel_safe = _bound_finite(self.dof_vel, _MAX_SAFE_DOF_VEL)
        last_dof_vel_safe = _bound_finite(self.last_dof_vel, _MAX_SAFE_DOF_VEL)
        dof_torques_safe = _bound_finite(self.dof_torques, _MAX_SAFE_DOF_TORQUE)
        feet_pos_safe = _bound_finite(self.feet_pos, _MAX_SAFE_BASE_POS_OFFSET)

        base_lin_vel_local = _bound_finite(
            quat_rotate_inverse(self.base_quat, base_lin_vel_safe), _MAX_SAFE_BASE_LIN_VEL
        )
        base_ang_vel_local = _bound_finite(
            quat_rotate_inverse(self.base_quat, base_ang_vel_safe), _MAX_SAFE_BASE_ANG_VEL
        )

        lin_vel_xy_sq = torch.sum(torch.square(base_lin_vel_local[:, :2]), dim=1)
        is_kneel_env = self._get_is_kneel_mask()
        is_pushed_stand = self.is_standing & (self.push_recovery_timer > 0.0) & (lin_vel_xy_sq > 0.01) & (~is_kneel_env)
        total_cmd = torch.norm(self.commands[:, :2], dim=1) + torch.abs(self.commands[:, 2])
        active_bool = ((total_cmd > self.gait_cmd_threshold) | is_pushed_stand) & (~is_kneel_env)
        active_float = active_bool.float()

        # 1. コマンド追従報酬（track_linear_velocity / track_angular_velocity / track_base_height）
        terrain_z = self._terrain.get_heights(base_pos_safe[:, :2]) if self._terrain is not None else 0.0
        base_h = _bound_finite(base_pos_safe[:, 2] - terrain_z, _MAX_SAFE_BASE_POS_OFFSET)
        xy_vel_err = torch.sum(torch.square(self.commands[:, :2] - base_lin_vel_local[:, :2]), dim=1)
        z_vel_err = torch.square(base_lin_vel_local[:, 2])
        wz_err = torch.square(self.commands[:, 2] - base_ang_vel_local[:, 2])
        wxy_err = torch.sum(torch.square(base_ang_vel_local[:, :2]), dim=1)

        if self.enable_height_cmd:
            crouch_alpha = torch.clamp(
                (self.nominal_base_height - self.height_commands)
                / max(1e-3, self.nominal_base_height - self.walk_min_height),
                0.0,
                1.0,
            )
            sigma_scale = torch.clamp(1.0 + (self.vel_sigma_max_scale - 1.0) * crouch_alpha, min=1e-4)
            vel_w_scale = 1.0 - (1.0 - self.vel_weight_min_scale) * crouch_alpha
            r_track_lin = torch.exp(-(xy_vel_err + 2.0 * z_vel_err) / (0.25 * sigma_scale)) * vel_w_scale
            r_track_ang = torch.exp(-(wz_err + 0.05 * wxy_err) / (0.5 * sigma_scale)) * vel_w_scale
            height_err_sq = torch.square(base_h - self.height_commands)
            p_track_base_height = 1.0 - (
                0.5 * torch.exp(-height_err_sq / (0.12**2)) + 0.5 * torch.exp(-height_err_sq / (0.08**2))
            )
            p_base_height = height_err_sq
        else:
            r_track_lin = torch.exp(-(xy_vel_err + 2.0 * z_vel_err) / 0.25)
            r_track_ang = torch.exp(-(wz_err + 0.05 * wxy_err) / 0.5)
            p_track_base_height = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
            p_base_height = torch.square(base_h - self.nominal_base_height)

        if self.curriculum_mode == "performance_gated" and self.enable_push:
            walk_mask_gate = ~self.is_standing
            if bool(walk_mask_gate.any()):
                raw_lin_gate = torch.exp(-(xy_vel_err[walk_mask_gate] + 2.0 * z_vel_err[walk_mask_gate]) / 0.25)
                cur_lin_gate = float(raw_lin_gate.mean().item())
                if math.isfinite(cur_lin_gate):
                    self._curriculum_track_lin_ema = 0.99 * self._curriculum_track_lin_ema + 0.01 * cur_lin_gate

        # 2. 速度領域別ガウス姿勢報酬（lower_body 時は制御対象脚関節のみで評価，片膝立ち時は IK 参照角へ切替）
        act_idx = self._action_idx_tensor
        active_ref_full = self._compute_active_ref_dof_pos()
        dof_err = _bound_finite(dof_pos_safe - active_ref_full, _MAX_SAFE_DOF_POS)
        dof_err_act = dof_err[:, act_idx]
        standing_mask = ((total_cmd < self.walking_threshold) & (~is_pushed_stand)).float()
        running_mask = ((total_cmd >= self.running_threshold) & (~is_pushed_stand)).float()
        walking_mask = 1.0 - standing_mask - running_mask

        assert self._pose_std_standing is not None
        assert self._pose_std_walking is not None
        assert self._pose_std_running is not None
        pose_std = (
            self._pose_std_standing.unsqueeze(0) * standing_mask.unsqueeze(1)
            + self._pose_std_walking.unsqueeze(0) * walking_mask.unsqueeze(1)
            + self._pose_std_running.unsqueeze(0) * running_mask.unsqueeze(1)
        )
        pose_std_act = pose_std[:, act_idx]
        is_squat_env = (
            (self.height_commands < (self.nominal_base_height - self.squat_pose_std_threshold)) & (~is_kneel_env)
            if self.enable_height_cmd
            else torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        )
        is_pitch_env = (
            (torch.abs(self.pitch_commands) > self.pitch_pose_std_threshold) & (~is_kneel_env)
            if self.enable_pitch_cmd
            else torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        )
        is_posture_relaxed = is_squat_env | is_pitch_env
        if self.enable_height_cmd or self.enable_pitch_cmd:
            if self._squat_relax_act_mask is not None and bool(self._squat_relax_act_mask.any()):
                relax_sag = is_posture_relaxed.unsqueeze(1) & self._squat_relax_act_mask.unsqueeze(0)
                pose_std_act = torch.where(
                    relax_sag,
                    torch.clamp(pose_std_act, min=self.squat_pose_std_min),
                    pose_std_act,
                )
            if (
                self.squat_hip_align_std_min > 0.0
                and self._squat_hip_align_act_mask is not None
                and bool(self._squat_hip_align_act_mask.any())
            ):
                relax_align = is_squat_env.unsqueeze(1) & self._squat_hip_align_act_mask.unsqueeze(0)
                pose_std_act = torch.where(
                    relax_align,
                    torch.clamp(pose_std_act, min=self.squat_hip_align_std_min),
                    pose_std_act,
                )
        if self.kneel_enabled and self._kneel_sagittal_act_mask is not None and bool(is_kneel_env.any()):
            kneel_std_act = torch.where(
                self._kneel_sagittal_act_mask.unsqueeze(0),
                torch.full_like(pose_std_act, self.kneel_pose_std_sagittal),
                torch.full_like(pose_std_act, self.kneel_pose_std_lateral),
            )
            pose_std_act = torch.where(is_kneel_env.unsqueeze(1), kneel_std_act, pose_std_act)
        pose_std_act = torch.clamp(pose_std_act, min=1e-4)
        r_pose = torch.exp(-torch.mean(torch.square(dof_err_act) / torch.square(pose_std_act), dim=1))

        # 3. 二足歩容タイミング整合（foot_gait: duty_threshold 基準のゼロセンタリングで静止フリーライドを排除）
        phase_l = (self.gait_phase / (2.0 * math.pi)) % 1.0
        phase_r = (phase_l + 0.5) % 1.0
        stance_l = phase_l < self.gait_duty_threshold
        stance_r = phase_r < self.gait_duty_threshold
        gait_match = 0.5 * (
            (stance_l == self.feet_contact[:, 0]).float() + (stance_r == self.feet_contact[:, 1]).float()
        )
        r_foot_gait = torch.where(
            active_bool,
            (gait_match - self.gait_duty_threshold) / max(0.1, 1.0 - self.gait_duty_threshold),
            torch.zeros(self.num_envs, device=self.device, dtype=torch.float32),
        )

        # 4. 生存ボーナスと転倒終了判定フラグ
        is_fallen = (self.fall_down_buf | self.excess_tilt_buf).float()
        r_alive = 1.0 - is_fallen

        # 5. 基準姿勢・角速度ペナルティ（orientation_reference="pelvis"時は骨盤基準＋ゼロオフセット目標ピッチ誤差罰）
        if self.orientation_reference == "pelvis":
            pelvis_rpy = quat_to_rpy(self.base_quat)
            target_pitch = (
                self.pitch_commands
                if self.enable_pitch_cmd
                else torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
            )
            pitch_err = pelvis_rpy[:, 1] - target_pitch
            p_body_orientation = torch.square(pelvis_rpy[:, 0]) + torch.square(pitch_err)
            p_pelvis_orientation = p_body_orientation
            p_body_ang_vel = torch.sum(torch.square(base_ang_vel_local[:, :2]), dim=1)
            p_track_pelvis_pitch = (
                1.0 - torch.exp(-torch.square(pitch_err) / (0.14**2))
                if self.enable_pitch_cmd
                else torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
            )
        else:
            torso_proj_g = get_gravity_orientation(self.torso_quat)
            p_body_orientation = torch.sum(torch.square(torso_proj_g[:, :2]), dim=1)
            pelvis_proj_g = get_gravity_orientation(self.base_quat)
            p_pelvis_orientation = torch.sum(torch.square(pelvis_proj_g[:, :2]), dim=1)
            p_body_ang_vel = torch.sum(torch.square(torso_ang_vel_safe[:, :2]), dim=1)
            p_track_pelvis_pitch = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)

        # 6. 静止時関節偏差ペナルティ（stand_still）および上半身維持・トルク飽和抑止
        #    しゃがみ時は矢状罰を外し，片膝立ち時は高さ遷移中のみ矢状重みを 0.25 へ緩和し収束後は IK 姿勢を保持する．
        stand_bool = ~active_bool
        if (self.enable_height_cmd or self.enable_pitch_cmd) and (
            self._squat_relax_act_mask is not None and bool(self._squat_relax_act_mask.any())
        ):
            stand_pos_weight = (~(is_posture_relaxed.unsqueeze(1) & self._squat_relax_act_mask.unsqueeze(0))).float()
            if self.kneel_enabled and self._kneel_sagittal_act_mask is not None and bool(is_kneel_env.any()):
                kneel_in_transition = torch.abs(base_h - self.height_commands) > 0.05
                kneel_sag_w = torch.where(kneel_in_transition, 0.25, 1.0).unsqueeze(1)
                kneel_w = torch.where(
                    self._kneel_sagittal_act_mask.unsqueeze(0),
                    kneel_sag_w,
                    torch.ones_like(stand_pos_weight),
                )
                stand_pos_weight = torch.where(is_kneel_env.unsqueeze(1), kneel_w, stand_pos_weight)
            p_stand_still_raw = torch.sum(
                stand_pos_weight * torch.square(dof_err_act) + 0.05 * torch.square(dof_vel_safe[:, act_idx]),
                dim=1,
            )
        else:
            p_stand_still_raw = torch.sum(torch.square(dof_err_act), dim=1)
        p_stand_still = torch.where(stand_bool, p_stand_still_raw, torch.zeros_like(p_stand_still_raw))

        if self._arm_static_idx_tensor is not None and self._arm_static_idx_tensor.numel() > 0:
            upper_err = _bound_finite(
                dof_pos_safe[:, self._arm_static_idx_tensor] - self.default_dof_pos[self._arm_static_idx_tensor].unsqueeze(0),
                _MAX_SAFE_DOF_POS,
            )
            p_upper_body_dev = torch.sum(torch.square(upper_err), dim=1)
        else:
            p_upper_body_dev = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)

        if self._left_sh_pitch_idx >= 0 and self._right_sh_pitch_idx >= 0:
            cmd_vx_clipped = torch.clamp(self.commands[:, 0], min=-0.5, max=1.0)
            swing_offset = self.arm_swing_amp * cmd_vx_clipped * active_float * torch.sin(self.gait_phase)
            ref_sh_l = self.default_dof_pos[self._left_sh_pitch_idx] - swing_offset
            ref_sh_r = self.default_dof_pos[self._right_sh_pitch_idx] + swing_offset
            p_arm_pitch_swing = torch.square(dof_pos_safe[:, self._left_sh_pitch_idx] - ref_sh_l) + torch.square(
                dof_pos_safe[:, self._right_sh_pitch_idx] - ref_sh_r
            )
        else:
            p_arm_pitch_swing = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)

        if self._effort_limit is not None:
            pd_demand_raw = torch.abs(
                self._current_kp[:, act_idx] * (self._last_target_dof_pos[:, act_idx] - dof_pos_safe[:, act_idx])
                - self._current_kd[:, act_idx] * dof_vel_safe[:, act_idx]
            )
            pd_demand = _bound_finite(pd_demand_raw, _MAX_SAFE_PD_DEMAND)
            demand_ratio = pd_demand / torch.clamp(self._effort_limit[act_idx].unsqueeze(0), min=1.0)
            p_torque_sat = torch.sum(torch.square(torch.clamp(demand_ratio - 0.75, min=0.0)), dim=1)
        else:
            p_torque_sat = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)

        # 7. 足底クリアランス・スリップ・着地衝撃緩和（Unitree-R1-Flat 準拠，二乗前クランプと torch.where で Inf*0 排除）
        if self._terrain is not None:
            foot_terrain_z_l = self._terrain.get_heights(feet_pos_safe[:, 0, :2])
            foot_terrain_z_r = self._terrain.get_heights(feet_pos_safe[:, 1, :2])
            foot_terrain_z = torch.stack([foot_terrain_z_l, foot_terrain_z_r], dim=1)
        else:
            foot_terrain_z = 0.0
        feet_clear_z = _bound_finite(
            (feet_pos_safe[:, :, 2] - foot_terrain_z) - self.foot_height_offset,
            _MAX_SAFE_FEET_CLEAR_Z,
        )
        feet_vel_xy = _bound_finite(self.feet_vel[:, :, :2], _MAX_SAFE_FEET_VEL)
        feet_vel_xy_norm = torch.norm(feet_vel_xy, dim=-1)
        p_foot_clearance_raw = torch.sum(torch.abs(feet_clear_z - self.swing_height) * feet_vel_xy_norm, dim=1)
        p_foot_clearance = torch.where(active_bool, p_foot_clearance_raw, torch.zeros_like(p_foot_clearance_raw))

        feet_vel_xy_sq = torch.sum(torch.square(feet_vel_xy), dim=-1)
        feet_vel_xy_sq_contact = torch.where(self.feet_contact, feet_vel_xy_sq, torch.zeros_like(feet_vel_xy_sq))
        p_foot_slip_raw = torch.sum(feet_vel_xy_sq_contact, dim=1)
        p_foot_slip = torch.where(active_bool, p_foot_slip_raw, torch.zeros_like(p_foot_slip_raw))

        body_w = float(w.get("body_weight_n", 0.0))
        max_cf = float(w.get("max_contact_force", 450.0))
        feet_vz = _bound_finite(self.feet_vel[:, :, 2], _MAX_SAFE_FEET_VEL)
        p_soft_landing, p_feet_contact_forces, p_landing_vel, foot_force_norm = self._compute_limb_impact_penalties(
            contacts=self.feet_contact,
            last_contacts=self.last_contacts,
            contact_forces=self.feet_contact_forces,
            clear_z=feet_clear_z,
            vel_z=feet_vz,
            active_mask=active_bool,
            body_w=body_w,
            impact_ratio=0.8,
            max_cf=max_cf,
            near_lo=-0.005,
            near_hi=0.045,
            vel_thresh=0.15,
        )

        # 7b. 膝リンク接地保護・片膝支持報酬（実機膝カバー保護および不要膝引きずり抑止）
        if self._left_knee_idx >= 0 and self._right_knee_idx >= 0:
            knees_pos_safe = _bound_finite(self.knees_pos, _MAX_SAFE_BASE_POS_OFFSET)
            if self._terrain is not None:
                kn_terr_z = torch.stack(
                    [
                        self._terrain.get_heights(knees_pos_safe[:, 0, :2]),
                        self._terrain.get_heights(knees_pos_safe[:, 1, :2]),
                    ],
                    dim=1,
                )
            else:
                kn_terr_z = 0.0
            knees_clear_z = _bound_finite(
                (knees_pos_safe[:, :, 2] - kn_terr_z) - self.kneel_knee_height_offset,
                _MAX_SAFE_FEET_CLEAR_Z,
            )
            knees_vz = _bound_finite(self.knees_vel[:, :, 2], _MAX_SAFE_FEET_VEL)
            max_knee_cf = float(w.get("max_knee_contact_force", 260.0))
            always_on = torch.ones_like(active_bool)
            (
                p_knee_soft_landing,
                p_knee_contact_forces,
                p_knee_landing_vel,
                knee_force_norm,
            ) = self._compute_limb_impact_penalties(
                contacts=self.knees_contact,
                last_contacts=self.last_knee_contacts,
                contact_forces=self.knees_contact_forces,
                clear_z=knees_clear_z,
                vel_z=knees_vz,
                active_mask=always_on,
                body_w=body_w,
                impact_ratio=0.5,
                max_cf=max_knee_cf,
                near_lo=-0.010,
                near_hi=0.060,
                vel_thresh=0.12,
            )
            rear_knee_is_left = self.kneel_side < 0.0
            rear_knee_mask = torch.stack([rear_knee_is_left, ~rear_knee_is_left], dim=1)
            kneel_soft_mask = rear_knee_mask & self.knees_contact & (knee_force_norm <= max_knee_cf)
            rear_knee_ok = kneel_soft_mask.any(dim=1).float()
            rear_toe_ok = (rear_knee_mask & self.feet_contact & (foot_force_norm <= max_cf)).any(dim=1).float()
            # 後膝の柔らかな接地（0.75）を前提とし，後足つま先も同時に柔接地したとき満点（1.0）を与える
            r_kneel_contact = torch.where(
                is_kneel_env,
                rear_knee_ok * (0.75 + 0.25 * rear_toe_ok),
                torch.zeros(self.num_envs, device=self.device, dtype=torch.float32),
            )
            bad_knees = torch.where(is_kneel_env.unsqueeze(1), self.knees_contact & (~rear_knee_mask), self.knees_contact)
            p_undesired_knee_contact = torch.sum(bad_knees.float(), dim=1)
        else:
            p_knee_soft_landing = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
            p_knee_contact_forces = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
            p_knee_landing_vel = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
            r_kneel_contact = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
            p_undesired_knee_contact = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)

        feet_proj_g = get_gravity_orientation(self.feet_quat.reshape(-1, 4)).reshape(self.num_envs, 2, 3)
        foot_tilt_sq = torch.sum(torch.square(feet_proj_g[:, :, :2]), dim=-1)
        front_foot_is_left = self.kneel_side >= 0.0
        kneel_flat_mask = torch.stack([front_foot_is_left, ~front_foot_is_left], dim=1)
        foot_flat_mask = torch.where(
            is_kneel_env.unsqueeze(1),
            kneel_flat_mask,
            self.feet_contact | (~active_bool).unsqueeze(1),
        )
        p_feet_orientation = torch.sum(
            torch.where(foot_flat_mask, foot_tilt_sq, torch.zeros_like(foot_tilt_sq)),
            dim=1,
        )

        stand_air_pen_biped = torch.sum((1.0 - self.feet_contact.float()) + feet_vel_xy_sq, dim=1)
        if self.kneel_enabled and self._left_knee_idx >= 0 and self._right_knee_idx >= 0 and bool(is_kneel_env.any()):
            front_idx = torch.where(front_foot_is_left, 0, 1)
            rear_idx = 1 - front_idx
            front_foot_pen = (1.0 - self.feet_contact[self._env_indices, front_idx].float()) + feet_vel_xy_sq[
                self._env_indices, front_idx
            ]
            knees_vel_xy = _bound_finite(self.knees_vel[:, :, :2], _MAX_SAFE_FEET_VEL)
            knees_vel_xy_sq = torch.sum(torch.square(knees_vel_xy), dim=-1)
            rear_knee_pen = (1.0 - self.knees_contact[self._env_indices, rear_idx].float()) + knees_vel_xy_sq[
                self._env_indices, rear_idx
            ]
            stand_air_pen = torch.where(is_kneel_env, front_foot_pen + rear_knee_pen, stand_air_pen_biped)
        else:
            stand_air_pen = stand_air_pen_biped
        p_stand_still_feet = torch.where(stand_bool, stand_air_pen, torch.zeros_like(stand_air_pen))

        # 8. 制御滑らかさ・物理可動域・生目標飽和超過・ベース高さ・左右足間幅の正則化
        p_action_rate = torch.sum(torch.square(self.actions - self.last_actions), dim=1)
        p_raw_action_excess = torch.sum(
            torch.square(torch.clamp(torch.abs(self._raw_unclipped_actions) - 10.0, min=0.0)),
            dim=1,
        )
        if self._dof_lower_limits is not None and self._dof_upper_limits is not None:
            raw_tgt_act = self._raw_target_dof_pos[:, act_idx]
            tgt_out_low = torch.clamp(self._dof_lower_limits[act_idx].unsqueeze(0) - raw_tgt_act, min=0.0)
            tgt_out_high = torch.clamp(raw_tgt_act - self._dof_upper_limits[act_idx].unsqueeze(0), min=0.0)
            p_target_limit_excess = torch.sum(torch.square(tgt_out_low) + torch.square(tgt_out_high), dim=1)
        else:
            p_target_limit_excess = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        if self._knee_idx_tensor is not None and self._knee_idx_tensor.numel() > 0:
            min_knee_req = torch.where(
                active_bool,
                torch.full((self.num_envs,), self.walking_knee_min_rad, device=self.device, dtype=torch.float32),
                torch.full((self.num_envs,), self.standing_knee_min_rad, device=self.device, dtype=torch.float32),
            )
            knee_shortfall = torch.clamp(
                min_knee_req.unsqueeze(1) - dof_pos_safe[:, self._knee_idx_tensor], min=0.0
            )
            p_knee_min_angle = torch.sum(torch.square(knee_shortfall), dim=1)
        else:
            p_knee_min_angle = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        safe_dt = max(1e-6, float(self.dt))
        dof_acc_act = _bound_finite((dof_vel_safe[:, act_idx] - last_dof_vel_safe[:, act_idx]) / safe_dt, _MAX_SAFE_DOF_ACC)
        p_joint_acc = torch.sum(torch.square(dof_acc_act), dim=1)
        p_joint_torques = torch.sum(torch.square(dof_torques_safe[:, act_idx]), dim=1)

        if self._dof_soft_lower_limits is not None and self._dof_soft_upper_limits is not None:
            out_low = torch.clamp(
                -(dof_pos_safe[:, act_idx] - self._dof_soft_lower_limits[act_idx].unsqueeze(0)), min=0.0
            )
            out_high = torch.clamp(
                dof_pos_safe[:, act_idx] - self._dof_soft_upper_limits[act_idx].unsqueeze(0), min=0.0
            )
            p_joint_pos_limits = torch.sum(out_low + out_high, dim=1)
        else:
            p_joint_pos_limits = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)

        if self.enable_height_cmd:
            toe_off = torch.tensor([0.11, 0.0, 0.0], device=self.device, dtype=torch.float32).unsqueeze(0).expand(
                self.num_envs, -1
            )
            heel_off = torch.tensor([-0.045, 0.0, 0.0], device=self.device, dtype=torch.float32).unsqueeze(0).expand(
                self.num_envs, -1
            )
            l_toe_w = feet_pos_safe[:, 0, :] + quat_rotate(self.feet_quat[:, 0, :], toe_off)
            r_toe_w = feet_pos_safe[:, 1, :] + quat_rotate(self.feet_quat[:, 1, :], toe_off)
            l_heel_w = feet_pos_safe[:, 0, :] + quat_rotate(self.feet_quat[:, 0, :], heel_off)
            r_heel_w = feet_pos_safe[:, 1, :] + quat_rotate(self.feet_quat[:, 1, :], heel_off)
            ankle_y = _bound_finite(
                quat_rotate_inverse(self.base_quat, feet_pos_safe[:, 0, :] - feet_pos_safe[:, 1, :])[:, 1],
                _MAX_SAFE_FEET_DIST,
            )
            toe_y = _bound_finite(quat_rotate_inverse(self.base_quat, l_toe_w - r_toe_w)[:, 1], _MAX_SAFE_FEET_DIST)
            heel_y = _bound_finite(quat_rotate_inverse(self.base_quat, l_heel_w - r_heel_w)[:, 1], _MAX_SAFE_FEET_DIST)
            min_lat = torch.minimum(ankle_y, torch.minimum(toe_y, heel_y))
            eff_nom_dist = torch.where(
                is_kneel_env,
                torch.full((self.num_envs,), self.kneel_nominal_feet_distance, device=self.device, dtype=torch.float32),
                torch.full((self.num_envs,), self.nominal_feet_distance, device=self.device, dtype=torch.float32),
            )
            eff_min_dist = torch.where(
                is_kneel_env,
                torch.full((self.num_envs,), self.kneel_min_feet_distance, device=self.device, dtype=torch.float32),
                torch.full((self.num_envs,), self.min_feet_distance, device=self.device, dtype=torch.float32),
            )
            dist_under = torch.clamp(eff_min_dist - min_lat, min=0.0)
            p_feet_distance = (
                torch.square(ankle_y - eff_nom_dist)
                + 0.5 * torch.square(toe_y - eff_nom_dist)
                + 0.5 * torch.square(heel_y - eff_nom_dist)
                + 4.0 * torch.square(dist_under)
            )
        else:
            feet_diff_local = quat_rotate_inverse(self.base_quat, feet_pos_safe[:, 0, :] - feet_pos_safe[:, 1, :])
            lat_dist = _bound_finite(torch.abs(feet_diff_local[:, 1]), _MAX_SAFE_FEET_DIST)
            dist_under = torch.clamp(self.min_feet_distance - lat_dist, min=0.0)
            p_feet_distance = torch.square(lat_dist - self.nominal_feet_distance) + 0.5 * torch.square(dist_under)

        # 全報酬項目に dt (0.02s) を乗算し，エピソード累積価値関数スケールを適切化
        step_reward = (
            float(w.get("track_linear_velocity", 1.5)) * r_track_lin
            + float(w.get("track_angular_velocity", 1.5)) * r_track_ang
            - abs(float(w.get("track_base_height", 0.0))) * p_track_base_height
            - abs(float(w.get("track_pelvis_pitch", 0.0))) * p_track_pelvis_pitch
            + float(w.get("pose", 1.0)) * r_pose
            + float(w.get("foot_gait", 0.5)) * r_foot_gait
            + float(w.get("alive", 0.1)) * r_alive
            + float(w.get("body_orientation_l2", -2.0)) * p_body_orientation
            + float(w.get("pelvis_orientation_l2", -0.5)) * p_pelvis_orientation
            + float(w.get("body_ang_vel", -0.05)) * p_body_ang_vel
            + float(w.get("stand_still", -1.0)) * p_stand_still
            + float(w.get("stand_still_feet_l2", 0.0)) * p_stand_still_feet
            + float(w.get("feet_orientation_l2", 0.0)) * p_feet_orientation
            + float(w.get("upper_body_deviation_l2", -2.0)) * p_upper_body_dev
            + float(w.get("arm_pitch_swing_tracking_l2", -0.5)) * p_arm_pitch_swing
            + float(w.get("torque_saturation_l2", -0.5)) * p_torque_sat
            + float(w.get("foot_clearance", -1.0)) * p_foot_clearance
            + float(w.get("foot_slip", -0.25)) * p_foot_slip
            + float(w.get("soft_landing", -0.001)) * p_soft_landing
            + float(w.get("feet_contact_forces_l2", 0.0)) * p_feet_contact_forces
            + float(w.get("landing_vel_l2", 0.0)) * p_landing_vel
            + float(w.get("action_rate_l2", -0.05)) * p_action_rate
            + float(w.get("raw_action_excess_l2", 0.0)) * p_raw_action_excess
            + float(w.get("target_limit_excess_l2", 0.0)) * p_target_limit_excess
            + float(w.get("knee_min_angle_l2", 0.0)) * p_knee_min_angle
            + float(w.get("joint_acc_l2", -2.5e-7)) * p_joint_acc
            + float(w.get("joint_pos_limits", -10.0)) * p_joint_pos_limits
            + float(w.get("joint_torques_l2", -1.0e-5)) * p_joint_torques
            + float(w.get("base_height_l2", -2.0)) * p_base_height
            + float(w.get("feet_distance", -0.5)) * p_feet_distance
            + float(w.get("kneel_contact", 0.0)) * r_kneel_contact
            + float(w.get("undesired_knee_contact", 0.0)) * p_undesired_knee_contact
            + float(w.get("knee_soft_landing", 0.0)) * p_knee_soft_landing
            + float(w.get("knee_contact_forces_l2", 0.0)) * p_knee_contact_forces
            + float(w.get("knee_landing_vel_l2", 0.0)) * p_knee_landing_vel
            + float(w.get("termination_penalty", -200.0)) * is_fallen
        )
        if self.kneel_enabled:
            self.extras["kneel_frac"] = float(is_kneel_env.float().mean().item())
            if bool(is_kneel_env.any()):
                self.extras["kneel_rear_contact_frac"] = float(r_kneel_contact[is_kneel_env].mean().item())
        raw_rew = step_reward * self.dt
        rew_nonfinite = ~torch.isfinite(raw_rew)
        diverged_buf = getattr(
            self,
            "_physics_diverged_buf",
            torch.zeros(self.num_envs, device=self.device, dtype=torch.bool),
        )
        rew_bad = rew_nonfinite | diverged_buf
        if bool(rew_bad.any()):
            if bool(rew_nonfinite.any()):
                self._log_physics_divergence(int(rew_nonfinite.sum().item()), reason="nonfinite_reward")
            fallback_rew = float(w.get("termination_penalty", -200.0)) * self.dt
            raw_rew = torch.where(rew_bad, torch.full_like(raw_rew, fallback_rew), raw_rew)
            self.fall_down_buf = self.fall_down_buf | rew_nonfinite
            self.reset_buf = self.reset_buf | rew_bad
            self.extras["fall_down"] = self.fall_down_buf.clone()
            prev_div = self.extras.get("physics_diverged", rew_bad)
            self.extras["physics_diverged"] = prev_div | rew_bad
        self.rew_buf = raw_rew

    def _check_termination(self) -> None:
        """転倒（骨盤および torso_link の高さ・傾斜角）およびタイムアウトの終了判定を行う．"""
        min_height = float(self.term_cfg.get("min_base_height", 0.52))
        max_roll = float(self.term_cfg.get("max_roll", 0.70))
        max_pitch = float(self.term_cfg.get("max_pitch", 0.70))
        abs_max_pitch = float(self.term_cfg.get("abs_max_pitch", 1.22))

        terrain_z = self._terrain.get_heights(self.base_pos[:, :2]) if self._terrain is not None else 0.0
        base_h = self.base_pos[:, 2] - terrain_z
        fall_down = base_h < min_height

        pelvis_rpy = quat_to_rpy(self.base_quat)
        target_pitch = (
            self.pitch_commands
            if self.enable_pitch_cmd
            else torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        )
        excess_tilt = (
            (torch.abs(pelvis_rpy[:, 0]) > max_roll)
            | (torch.abs(pelvis_rpy[:, 1] - target_pitch) > max_pitch)
            | (torch.abs(pelvis_rpy[:, 1]) > abs_max_pitch)
        )
        if self.check_torso_tilt:
            torso_rpy = quat_to_rpy(self.torso_quat)
            excess_tilt = excess_tilt | (torch.abs(torso_rpy[:, 0]) > max_roll) | (torch.abs(torso_rpy[:, 1]) > max_pitch)
        else:
            torso_rpy = None

        nonfinite_pose = (~torch.isfinite(base_h)) | (~torch.isfinite(pelvis_rpy)).any(dim=1)
        if torso_rpy is not None:
            nonfinite_pose = nonfinite_pose | (~torch.isfinite(torso_rpy)).any(dim=1)
        diverged = getattr(
            self,
            "_physics_diverged_buf",
            torch.zeros(self.num_envs, device=self.device, dtype=torch.bool),
        )
        fall_down = fall_down | diverged | nonfinite_pose

        self.fall_down_buf = fall_down
        self.excess_tilt_buf = excess_tilt
        self.timeout_buf = self.episode_length_buf >= self.max_episode_length
        self.reset_buf = fall_down | excess_tilt | self.timeout_buf
        self.extras["time_outs"] = self.timeout_buf.clone()
        self.extras["fall_down"] = fall_down.clone()
        self.extras["excess_tilt"] = excess_tilt.clone()
        self.extras["physics_diverged"] = diverged.clone()


# クラスエイリアス（拡張互換性確保）
UnitreeG1_Env = UnitreeG1
UnitreeG1Env = UnitreeG1
